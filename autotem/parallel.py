"""High-throughput multi-port parallel TEM twin pool for 128-core workstations.

Allocates conflict-free ephemeral ports (17500+/18500+/19500+) via live bind checks,
boots W isolated EDMORE TEM twins concurrently (python or official chrome engine),
executes (task, seed) evaluations in parallel with guaranteed teardown, and aggregates
exact official MLM3 scores.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import io
import json
import os
import queue
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import EvalMode, _official_task_score, _run_one_trial, discover_skills
from .paths import ensure_vendor_paths, get_git_sha, load_verified_splits
from .twin_manager import EngineMode, TwinServer, is_port_free


@dataclass(frozen=True)
class PortSlot:
    worker_id: int
    port: int
    link_port: int
    workbench_port: int


_PORT_ALLOC_LOCK = threading.Lock()
_PORT_CURSOR = 0
_PORT_LOCK_FILE = Path(tempfile.gettempdir()) / "autotem_port_alloc.lock"
_PORT_CURSOR_FILE = Path(tempfile.gettempdir()) / "autotem_port_cursor.txt"


def allocate_port_slots(
    n_workers: int,
    base_port: int = 17500,
    base_link: int = 18500,
    base_workbench: int = 19500,
    need_workbench: bool = False,
) -> list[PortSlot]:
    """Thread- and process-safely allocate n_workers disjoint, currently free port triplets."""
    global _PORT_CURSOR
    slots: list[PortSlot] = []
    with _PORT_ALLOC_LOCK:
        _PORT_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_PORT_LOCK_FILE, "a+", encoding="utf-8") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                cursor = _PORT_CURSOR
                if _PORT_CURSOR_FILE.exists():
                    try:
                        cursor = max(cursor, int(_PORT_CURSOR_FILE.read_text(encoding="utf-8").strip()))
                    except Exception:
                        pass
                checked = 0
                while len(slots) < n_workers and checked < 800:
                    offset = cursor % 800
                    cursor += 1
                    checked += 1
                    p = base_port + offset
                    lp = base_link + offset
                    wp = base_workbench + offset
                    ok = is_port_free(p) and is_port_free(lp) and (not need_workbench or is_port_free(wp))
                    if ok:
                        slots.append(PortSlot(worker_id=len(slots), port=p, link_port=lp, workbench_port=wp))
                _PORT_CURSOR = cursor
                try:
                    _PORT_CURSOR_FILE.write_text(str(cursor), encoding="utf-8")
                except Exception:
                    pass
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
    if len(slots) < n_workers:
        raise RuntimeError(f"Could only allocate {len(slots)}/{n_workers} free port slots.")
    return slots


def evaluate_parallel(
    skills_path: Path,
    seeds: list[int],
    tasks: list[str] | None = None,
    engine: EngineMode = "python",
    mode: EvalMode = "isolated",
    specimen: str | None = None,
    workers: int = 6,
    fresh_twin_per_trial: bool = True,
    enforce_compliance: bool = True,
    log_dir: Path | None = None,
    out_path: Path | None = None,
    split_name: str = "custom",
    load_splits_metadata: bool = True,
    capture_frames_dir: Path | None = None,
) -> dict[str, Any]:
    """Run (task, seed) evaluations concurrently across W isolated EDMORE TEM twin servers.

    Notes:
    - Defaults to fresh_twin_per_trial=True for strictly zero state carryover between trials.
    - Pass fresh_twin_per_trial=False ONLY for fast pooled diagnostics (labeled in report mode).
    - For official sequential single-twin carryover proof, use autotem.evaluator.evaluate_skills
      with mode='official-sequential' (which intentionally runs serially on ONE twin).
    """
    if mode == "official-sequential":
        raise ValueError(
            "official-sequential must run on one shared twin; use autotem.evaluator.evaluate_skills."
        )

    ensure_vendor_paths()
    splits_sha = load_verified_splits()["_verified_sha256"] if load_splits_metadata else "dev-sidecar-isolated"
    from mlm3 import skills as skills_mod

    official_tasks: list[str] = list(skills_mod.TASKS)
    run_tasks = list(tasks) if tasks else list(official_tasks)
    discovered = discover_skills(skills_path)

    jobs: list[tuple[str, int, Path, dict[str, Any]]] = []
    missing_tasks: list[str] = []
    for task in run_tasks:
        if task not in discovered:
            missing_tasks.append(task)
            continue
        skill_file, comp = discovered[task]
        for seed in seeds:
            jobs.append((task, seed, skill_file, comp))

    n_workers = max(1, min(workers, len(jobs))) if jobs else 1
    slots = allocate_port_slots(n_workers, need_workbench=(engine == "chrome"))

    t_all0 = time.perf_counter()
    job_q: queue.Queue[tuple[str, int, Path, dict[str, Any]]] = queue.Queue()
    for j in jobs:
        job_q.put(j)

    results_by_task: dict[str, list[dict[str, Any]]] = {t: [] for t in run_tasks}
    startup_records: list[dict[str, Any]] = []
    lock = threading.Lock()
    print_lock = threading.Lock()

    def _worker_loop(slot: PortSlot) -> None:
        if fresh_twin_per_trial:
            while True:
                try:
                    task, seed, skill_file, comp = job_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    with TwinServer(
                        engine=engine,
                        port=slot.port,
                        link_port=slot.link_port,
                        workbench_port=slot.workbench_port,
                        log_dir=log_dir,
                    ) as srv:
                        assert srv.startup_info is not None
                        with lock:
                            startup_records.append(srv.startup_info.__dict__)
                        m = skills_mod.connect(slot.port)
                        try:
                            r = _run_one_trial(
                                skills_mod,
                                m,
                                task,
                                seed,
                                skill_file,
                                comp,
                                mode=mode,
                                specimen=specimen,
                                enforce_compliance=enforce_compliance,
                                capture_frames_dir=capture_frames_dir,
                            )
                        finally:
                            with contextlib.redirect_stdout(io.StringIO()):
                                try:
                                    m.disconnect()
                                except Exception:
                                    pass
                    r["worker_id"] = slot.worker_id
                    r["port"] = slot.port
                    with lock:
                        results_by_task[task].append(r)
                    with print_lock:
                        print(
                            f"[w{slot.worker_id:02d}/{engine}] {task:20s} seed={seed:3d} "
                            f"{'PASS' if r['ok'] else 'FAIL'} {r['seconds']:6.2f}s "
                            f"imgs={r['trace_summary']['n_images']:2d} "
                            f"{json.dumps(r['check_details'], default=float)}",
                            flush=True,
                        )
                finally:
                    job_q.task_done()
        else:
            with TwinServer(
                engine=engine,
                port=slot.port,
                link_port=slot.link_port,
                workbench_port=slot.workbench_port,
                log_dir=log_dir,
            ) as srv:
                assert srv.startup_info is not None
                with lock:
                    startup_records.append(srv.startup_info.__dict__)
                m = skills_mod.connect(slot.port)
                try:
                    while True:
                        try:
                            task, seed, skill_file, comp = job_q.get_nowait()
                        except queue.Empty:
                            break
                        try:
                            r = _run_one_trial(
                                skills_mod,
                                m,
                                task,
                                seed,
                                skill_file,
                                comp,
                                mode=mode,
                                specimen=specimen,
                                enforce_compliance=enforce_compliance,
                                capture_frames_dir=capture_frames_dir,
                            )
                            r["worker_id"] = slot.worker_id
                            r["port"] = slot.port
                            with lock:
                                results_by_task[task].append(r)
                            with print_lock:
                                print(
                                    f"[w{slot.worker_id:02d}/{engine}] {task:20s} seed={seed:3d} "
                                    f"{'PASS' if r['ok'] else 'FAIL'} {r['seconds']:6.2f}s "
                                    f"imgs={r['trace_summary']['n_images']:2d} "
                                    f"{json.dumps(r['check_details'], default=float)}",
                                    flush=True,
                                )
                        finally:
                            job_q.task_done()
                finally:
                    with contextlib.redirect_stdout(io.StringIO()):
                        try:
                            m.disconnect()
                        except Exception:
                            pass

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker_loop, slot) for slot in slots]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    task_results: dict[str, Any] = {}
    for task in run_tasks:
        if task in missing_tasks:
            task_results[task] = {
                "score": 0.0,
                "success_rate": 0.0,
                "pass_all_seeds": False,
                "mean_seconds": 0.0,
                "note": "no skill",
                "runs": [],
            }
            continue
        runs = sorted(results_by_task[task], key=lambda x: x["seed"])
        score, rate, mean_t, official_mean_t = _official_task_score(runs)
        _sf, comp = discovered[task]
        task_results[task] = {
            "score": score,
            "success_rate": rate,
            "pass_all_seeds": bool(runs and all(r["ok"] for r in runs)),
            "mean_seconds": mean_t,
            "official_mean_seconds": official_mean_t,
            "compliance": comp,
            "runs": runs,
        }

    official_5task_score = float(
        np.mean([task_results.get(t, {"score": 0.0})["score"] for t in official_tasks])
    )
    subset_scores = [task_results[t]["score"] for t in run_tasks if t in task_results]
    subset_mean_score = float(np.mean(subset_scores)) if subset_scores else 0.0
    total_wall = time.perf_counter() - t_all0
    sum_trial_s = sum(
        r["seconds"] for t in run_tasks for r in task_results.get(t, {}).get("runs", [])
    )

    provenance = "MEASURED" if engine == "chrome" else "DIAGNOSTIC"
    mode_label = (
        f"parallel-{mode}"
        if fresh_twin_per_trial
        else f"parallel-{mode}-pooled-diagnostic"
    )
    report = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "provenance": provenance,
        "engine": engine,
        "mode": mode_label,
        "workers": n_workers,
        "fresh_twin_per_trial": fresh_twin_per_trial,
        "specimen_override": specimen,
        "split": split_name,
        "splits_sha256": splits_sha,
        "seeds": seeds,
        "requested_tasks": run_tasks,
        "skills_path": str(skills_path),
        "official_5task_score": round(official_5task_score, 5),
        "subset_mean_score": round(subset_mean_score, 5),
        "tasks_passing_all_seeds": sum(
            1 for t in run_tasks if task_results.get(t, {}).get("pass_all_seeds")
        ),
        "sum_trial_seconds": round(sum_trial_s, 3),
        "total_wall_seconds": round(total_wall, 3),
        "effective_parallel_speedup": round(sum_trial_s / max(total_wall, 1e-6), 2),
        "twin_startups": startup_records[:12],
        "tasks": task_results,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    splits_doc = load_verified_splits()
    split_names = list(splits_doc["splits"].keys())

    ap = argparse.ArgumentParser(description="Parallel multi-port AutoTEM evaluator.")
    ap.add_argument("--skills", required=True)
    ap.add_argument("--split", choices=split_names, default="dev_seeds")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--mode", choices=["isolated", "transfer", "targeted-transfer"], default="isolated")
    ap.add_argument("--specimen")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fresh-twin-per-trial", action="store_true", default=True)
    ap.add_argument("--reuse-twin-pool", action="store_true", help="Diagnostic only: reuse twins across trials on a worker.")
    ap.add_argument("--log-dir")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    seeds = args.seeds if args.seeds else list(splits_doc["splits"][args.split])
    rep = evaluate_parallel(
        skills_path=Path(args.skills),
        seeds=seeds,
        tasks=args.tasks,
        engine=args.engine,
        mode=args.mode,
        specimen=args.specimen,
        workers=args.workers,
        fresh_twin_per_trial=not args.reuse_twin_pool,
        log_dir=Path(args.log_dir) if args.log_dir else None,
        out_path=Path(args.out) if args.out else None,
        split_name="explicit" if args.seeds else args.split,
    )
    print(
        f"\nPARALLEL SUMMARY [{rep['provenance']}/{rep['engine']}/w={rep['workers']}] "
        f"official_5task={rep['official_5task_score']:.4f} "
        f"subset_mean={rep['subset_mean_score']:.4f} "
        f"pass^k={rep['tasks_passing_all_seeds']}/{len(rep['requested_tasks'])} "
        f"trial_sum={rep['sum_trial_seconds']:.1f}s wall={rep['total_wall_seconds']:.1f}s "
        f"speedup={rep['effective_parallel_speedup']:.2f}x"
    )


if __name__ == "__main__":
    main()
