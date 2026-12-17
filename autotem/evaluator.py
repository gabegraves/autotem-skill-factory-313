"""Structured diagnostic & official evaluation harness for Challenge 3.13."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .compliance import MicroscopeProxy, check_skill_file, get_captured_frames, get_proxy_trace
from .diagnostics import classify_failure_modes, render_failure_panel
from .paths import ensure_vendor_paths, get_git_sha, load_verified_splits
from .twin_manager import EngineMode, TwinServer

EvalMode = Literal["isolated", "official-sequential", "transfer", "targeted-transfer"]


def _empty_trace_summary() -> dict[str, Any]:
    return {
        "n_calls": 0,
        "n_images": 0,
        "images": [],
        "calls_head": [],
        "calls_tail": [],
    }


def _official_task_score(runs: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    """Compute (score, success_rate, raw_mean_s, official_rounded_mean_s) matching upstream mlm3.skills."""
    if not runs:
        return 0.0, 0.0, 0.0, 0.0
    rate = float(np.mean([r["ok"] for r in runs]))
    raw_mean = float(np.mean([float(r["seconds"]) for r in runs]))
    official_mean = float(np.mean([round(float(r["seconds"]), 1) for r in runs]))
    score = round(rate / (1.0 + official_mean / 300.0), 5)
    return score, round(rate, 5), round(raw_mean, 3), round(official_mean, 3)


def _stage_snapshot(m: Any) -> dict[str, float | None]:
    p = m.specimen.stage.position
    return {
        "x_nm": round(float(p.x) * 1e9, 3) if p.x is not None else None,
        "y_nm": round(float(p.y) * 1e9, 3) if p.y is not None else None,
        "z_um": round(float(p.z) * 1e6, 4) if p.z is not None else None,
        "a_deg": round(math.degrees(float(p.a)), 4) if p.a is not None else None,
        "b_deg": round(math.degrees(float(p.b)), 4) if getattr(p, "b", None) is not None else None,
    }


def _load_skill_module(path: Path) -> tuple[Any, dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("autotem_skill_" + path.stem, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load skill module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = getattr(mod, "SKILL", None)
    if not isinstance(meta, dict) or not hasattr(mod, "run"):
        raise ValueError(f"{path} must define SKILL dict and run(microscope, **params).")
    return mod, meta


def discover_skills(skills_path: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Return mapping task_name -> (file_path, compliance_dict) for a folder or single .py file."""
    files = [skills_path] if skills_path.is_file() else sorted(skills_path.glob("*.py"))
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for f in files:
        if f.name.startswith("__"):
            continue
        rep = check_skill_file(f)
        task = rep.skill_meta.get("task") or rep.skill_meta.get("name")
        if task:
            found[str(task)] = (f, rep.to_dict())
    return found


# Chosen from nominal specimen morphology before evaluating either version.
# The skill receives size and aspect only, just as it does on the official task.
TRANSFER_QUERIES = {
    "FeOx_core_shell": ((10, 30), (1, 1.6)),
    "MgO_cubes_on_lacey": ((20, 60), (1, 1.6)),
    "MgO_small_cubes": ((10, 30), (1, 1.6)),
    "Ag_nanoprisms": ((20, 60), (1, 1.6)),
    "needles_on_holey": ((40, 120), (3, 50)),
}


def _prepare_transfer(
    skills_mod: Any, m: Any, task: str, seed: int, specimen: str, *, targeted: bool = False
) -> tuple[dict, dict]:
    """Prepare an alternate specimen. Only the diagnostic localization query can change."""
    if targeted and (task != "find_particles" or specimen not in TRANSFER_QUERIES):
        raise ValueError("Targeted transfer requires find_particles and a declared specimen")
    if task == "find_particles":
        rng = skills_mod._base(m, specimen, seed, 20_000, task)
        lo = float(rng.choice([10, 20, 40]))
        size = [lo, lo * 3]
        aspect = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
        if targeted:
            size, aspect = map(list, TRANSFER_QUERIES[specimen])
        p = m.specimen.stage.position
        return {"size_nm": size, "aspect": aspect}, {
            "centre_nm": (p.x * 1e9, p.y * 1e9),
            "offset_nm": skills_mod._frame_offset(m),
            "specimen": specimen,
        }
    if task == "raster_count":
        rng = skills_mod._base(m, specimen, seed, 20_000, task)
        x0, y0 = rng.uniform(-3000, 1000, 2)
        return {"region_nm": [x0, y0, x0 + 2000.0, y0 + 2000.0]}, {
            "specimen": specimen,
            "offset_nm": skills_mod._frame_offset(m),
        }
    raise ValueError(f"Transfer mode only applies to find_particles and raster_count (got '{task}').")


def _check_transfer(skills_mod: Any, task: str, params: dict, truth: dict, result: Any) -> tuple[bool, dict]:
    specimen = truth["specimen"]
    # Match the upstream starting image frame for both particle tasks.
    ox, oy = truth["offset_nm"]
    if task == "find_particles":
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = [
            p
            for p in skills_mod._particles(specimen, cx - 3000, cy - 3000, cx + 3000, cy + 3000)
            if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
            and params["aspect"][0] <= skills_mod._aspect(p) <= params["aspect"][1]
        ]
        found = [(float(x) + ox, float(y) + oy) for x, y in (result or {}).get("positions_nm", [])]
        used: set[int] = set()
        tp = 0
        for x, y in found:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    used.add(i)
                    tp += 1
                    break
        prec = tp / len(found) if found else 0.0
        rec = tp / len(ps) if ps else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return f1 >= 0.6, {
            "specimen": specimen,
            "true": len(ps),
            "found": len(found),
            "matched": tp,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    if task == "raster_count":
        x0, y0, x1, y1 = params["region_nm"]
        n_true = len(skills_mod._particles(specimen, x0 + ox, y0 + oy, x1 + ox, y1 + oy))
        n = int((result or {}).get("count", -1))
        err = abs(n - n_true) / max(n_true, 1)
        return err <= 0.15, {
            "specimen": specimen,
            "true": n_true,
            "count": n,
            "relative_error": round(err, 4),
        }
    raise ValueError(f"Unsupported transfer task '{task}'")


def _run_one_trial(
    skills_mod: Any,
    m: Any,
    task: str,
    seed: int,
    skill_path: Path,
    compliance_dict: dict[str, Any],
    mode: EvalMode,
    specimen: str | None = None,
    enforce_compliance: bool = True,
    capture_frames_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one (task, seed) trial with MicroscopeProxy and full structured diagnostics."""
    src_hash = hashlib.sha256(skill_path.read_bytes()).hexdigest()[:12]
    transfer = mode in ("transfer", "targeted-transfer")
    specimen_label = specimen if transfer else (
        "MgO_Au_ZnO_powder" if task == "find_particles" else "Au_on_holey_carbon"
    )
    if enforce_compliance and not compliance_dict["ok"]:
        return {
            "task": task,
            "seed": seed,
            "specimen": specimen_label,
            "ok": False,
            "seconds": 0.0,
            "prep_seconds": 0.0,
            "skill_path": str(skill_path),
            "source_sha256_12": src_hash,
            "compliance": compliance_dict,
            "params": {},
            "returned": {},
            "error": "Stage-0 compliance failed: " + "; ".join(compliance_dict["violations"]),
            "traceback_tail": None,
            "check_error": None,
            "check_details": {},
            "metrics_before": {},
            "metrics_after": {},
            "stage_before": {},
            "stage_after": {},
            "trace_summary": _empty_trace_summary(),
        }

    try:
        mod, _meta = _load_skill_module(skill_path)
    except Exception as exc:
        tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-4:])
        return {
            "task": task,
            "seed": seed,
            "specimen": specimen_label,
            "ok": False,
            "seconds": 0.0,
            "prep_seconds": 0.0,
            "skill_path": str(skill_path),
            "source_sha256_12": src_hash,
            "compliance": compliance_dict,
            "params": {},
            "returned": {},
            "error": f"Skill import failed: {exc!r}",
            "traceback_tail": tb_tail,
            "check_error": None,
            "check_details": {},
            "metrics_before": {},
            "metrics_after": {},
            "stage_before": {},
            "stage_after": {},
            "trace_summary": _empty_trace_summary(),
        }

    t_prep0 = time.perf_counter()
    if transfer:
        assert specimen is not None
        params, truth = _prepare_transfer(
            skills_mod, m, task, seed, specimen, targeted=mode == "targeted-transfer"
        )
    else:
        params, truth = skills_mod.prepare(m, task, seed)
    prep_s = time.perf_counter() - t_prep0

    metrics_before = skills_mod.metrics(m)
    stage_before = _stage_snapshot(m)

    proxy = MicroscopeProxy(m, capture_frames=(capture_frames_dir is not None))
    err_str: str | None = None
    tb_tail: str | None = None
    out: Any = {}

    t0 = time.perf_counter()
    try:
        out = mod.run(proxy, **params)
    except Exception as exc:
        err_str = repr(exc)
        tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-4:])
        out = {}
    run_s = time.perf_counter() - t0

    metrics_after = skills_mod.metrics(m)
    stage_after = _stage_snapshot(m)
    trace = get_proxy_trace(proxy)

    check_err: str | None = None
    try:
        if transfer:
            ok, details = _check_transfer(skills_mod, task, params, truth, out)
        else:
            ok, details = skills_mod.check(m, task, params, truth, out)
    except Exception as exc:
        ok = False
        details = {}
        check_err = f"check() crashed on skill output: {exc!r}"

    record: dict[str, Any] = {
        "task": task,
        "seed": seed,
        "specimen": specimen_label,
        "ok": bool(ok),
        "seconds": round(run_s, 3),
        "prep_seconds": round(prep_s, 3),
        "skill_path": str(skill_path),
        "source_sha256_12": src_hash,
        "params": params,
        "returned": out if isinstance(out, dict) and len(json.dumps(out, default=str)) < 2000 else {
            "type": type(out).__name__,
            "keys": list(out.keys()) if isinstance(out, dict) else None,
            "summary_len": len(out) if hasattr(out, "__len__") else None,
        },
        "error": err_str,
        "traceback_tail": tb_tail,
        "check_error": check_err,
        "check_details": details,
        "metrics_before": {
            k: metrics_before.get(k)
            for k in ("defocus_nm", "eucentricZ_um", "c2Aperture", "beamShift", "c2Stig")
        },
        "metrics_after": {
            k: metrics_after.get(k)
            for k in ("defocus_nm", "eucentricZ_um", "c2Aperture", "beamShift", "c2Stig")
        },
        "stage_before": stage_before,
        "stage_after": stage_after,
        "trace_summary": {
            "n_calls": trace["n_calls"],
            "n_images": trace["n_images"],
            "images": trace["images"][:12],
            "calls_head": trace["calls"][:15],
            "calls_tail": trace["calls"][-10:] if len(trace["calls"]) > 15 else [],
        },
    }
    record["failure_tags"] = classify_failure_modes(task, record)
    if capture_frames_dir is not None and not ok:
        frames = get_captured_frames(proxy)
        if frames:
            panel_path = Path(capture_frames_dir) / f"{task}_seed{seed}.png"
            rendered = render_failure_panel(
                frames,
                title=f"{task} · seed {seed} · FAIL ({', '.join(record['failure_tags'][:3]) or 'failed'})",
                out_png=panel_path,
            )
            if rendered is not None:
                record["failure_panel_png"] = str(rendered)
    return record


def evaluate_skills(
    skills_path: Path,
    seeds: list[int],
    tasks: list[str] | None = None,
    engine: EngineMode = "python",
    mode: EvalMode = "official-sequential",
    specimen: str | None = None,
    port: int = 7524,
    link_port: int = 8777,
    workbench_port: int = 8780,
    enforce_compliance: bool = True,
    log_dir: Path | None = None,
    out_path: Path | None = None,
    split_name: str = "custom",
) -> dict[str, Any]:
    """Run full structured evaluation with exact official MLM3 scoring formula."""
    ensure_vendor_paths()
    splits_doc = load_verified_splits()
    from mlm3 import skills as skills_mod

    official_tasks: list[str] = list(skills_mod.TASKS)
    run_tasks = list(tasks) if tasks else list(official_tasks)
    discovered = discover_skills(skills_path)

    provenance = "MEASURED" if engine == "chrome" else "DIAGNOSTIC"
    t_all0 = time.perf_counter()

    task_results: dict[str, Any] = {}
    startup_records: list[dict[str, Any]] = []

    if mode == "official-sequential":
        with TwinServer(
            engine=engine,
            port=port,
            link_port=link_port,
            workbench_port=workbench_port,
            log_dir=log_dir,
        ) as srv:
            assert srv.startup_info is not None
            startup_records.append(srv.startup_info.__dict__)
            m = skills_mod.connect(port)
            try:
                for task in run_tasks:
                    if task not in discovered:
                        task_results[task] = {
                            "score": 0.0,
                            "success_rate": 0.0,
                            "pass_all_seeds": False,
                            "mean_seconds": 0.0,
                            "note": "no skill",
                            "runs": [],
                        }
                        continue
                    skill_file, comp = discovered[task]
                    runs = []
                    for seed in seeds:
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
                        )
                        runs.append(r)
                        print(
                            f"[{engine}/{mode}] {task:20s} seed={seed:3d} "
                            f"{'PASS' if r['ok'] else 'FAIL'} {r['seconds']:6.2f}s "
                            f"imgs={r['trace_summary']['n_images']:2d} {json.dumps(r['check_details'], default=float)}",
                            flush=True,
                        )
                    score, rate, mean_t, official_mean_t = _official_task_score(runs)
                    task_results[task] = {
                        "score": score,
                        "success_rate": rate,
                        "pass_all_seeds": bool(runs and all(r["ok"] for r in runs)),
                        "mean_seconds": mean_t,
                        "official_mean_seconds": official_mean_t,
                        "compliance": comp,
                        "runs": runs,
                    }
            finally:
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        m.disconnect()
                    except Exception:
                        pass
    else:
        # isolated or transfer: fresh twin per (task, seed) so zero state carryover
        for task in run_tasks:
            if task not in discovered:
                task_results[task] = {
                    "score": 0.0,
                    "success_rate": 0.0,
                    "pass_all_seeds": False,
                    "mean_seconds": 0.0,
                    "note": "no skill",
                    "runs": [],
                }
                continue
            skill_file, comp = discovered[task]
            runs = []
            for seed in seeds:
                with TwinServer(
                    engine=engine,
                    port=port,
                    link_port=link_port,
                    workbench_port=workbench_port,
                    log_dir=log_dir,
                ) as srv:
                    assert srv.startup_info is not None
                    startup_records.append(srv.startup_info.__dict__)
                    m = skills_mod.connect(port)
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
                        )
                        runs.append(r)
                        print(
                            f"[{engine}/{mode}] {task:20s} seed={seed:3d} "
                            f"{'PASS' if r['ok'] else 'FAIL'} {r['seconds']:6.2f}s "
                            f"imgs={r['trace_summary']['n_images']:2d} {json.dumps(r['check_details'], default=float)}",
                            flush=True,
                        )
                    finally:
                        with contextlib.redirect_stdout(io.StringIO()):
                            try:
                                m.disconnect()
                            except Exception:
                                pass
            score, rate, mean_t, official_mean_t = _official_task_score(runs)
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

    report = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "provenance": provenance,
        "engine": engine,
        "mode": mode,
        "specimen_override": specimen,
        "split": split_name,
        "splits_sha256": splits_doc["_verified_sha256"],
        "seeds": seeds,
        "requested_tasks": run_tasks,
        "skills_path": str(skills_path),
        "official_5task_score": round(official_5task_score, 5),
        "subset_mean_score": round(subset_mean_score, 5),
        "tasks_passing_all_seeds": sum(
            1 for t in run_tasks if task_results.get(t, {}).get("pass_all_seeds")
        ),
        "total_wall_seconds": round(time.perf_counter() - t_all0, 3),
        "twin_startups": startup_records[:6],
        "tasks": task_results,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    splits_doc = load_verified_splits()
    split_names = list(splits_doc["splits"].keys())

    ap = argparse.ArgumentParser(description="AutoTEM Challenge 3.13 evaluation harness.")
    ap.add_argument("--skills", required=True, help="Folder of skill .py files or a single skill .py file.")
    ap.add_argument("--split", choices=split_names, default="smoke_seeds", help="Pre-registered split name.")
    ap.add_argument("--seeds", nargs="*", type=int, help="Explicit seed list (overrides --split).")
    ap.add_argument("--tasks", nargs="*", help="Subset of official tasks to evaluate.")
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--mode", choices=["isolated", "official-sequential", "transfer", "targeted-transfer"], default="official-sequential")
    ap.add_argument("--specimen", help="Unseen specimen name (required when --mode transfer).")
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--link-port", type=int, default=8777)
    ap.add_argument("--workbench-port", type=int, default=8780)
    ap.add_argument("--allow-noncompliant", action="store_true")
    ap.add_argument("--log-dir", help="Optional directory for twin server logs.")
    ap.add_argument("--out", help="Path to write JSON evaluation receipt.")
    args = ap.parse_args(argv)

    seeds = args.seeds if args.seeds else list(splits_doc["splits"][args.split])
    split_label = "explicit" if args.seeds else args.split

    rep = evaluate_skills(
        skills_path=Path(args.skills),
        seeds=seeds,
        tasks=args.tasks,
        engine=args.engine,
        mode=args.mode,
        specimen=args.specimen,
        port=args.port,
        link_port=args.link_port,
        workbench_port=args.workbench_port,
        enforce_compliance=not args.allow_noncompliant,
        log_dir=Path(args.log_dir) if args.log_dir else None,
        out_path=Path(args.out) if args.out else None,
        split_name=split_label,
    )
    print(
        f"\nSUMMARY [{rep['provenance']}/{rep['engine']}/{rep['mode']}] "
        f"official_5task={rep['official_5task_score']:.4f} "
        f"subset_mean={rep['subset_mean_score']:.4f} "
        f"pass^k={rep['tasks_passing_all_seeds']}/{len(rep['requested_tasks'])} "
        f"wall={rep['total_wall_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
