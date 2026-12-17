"""Regrade interrupted validation jobs without repeating synthesis or replacing a valid score."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from autotem.paths import REPO_ROOT, load_verified_splits


def read(path):
    return json.loads(path.read_text())


def source(trial, task):
    return trial / "artifacts/app/skills" / f"{task}.py"


def classify(trial, task, seeds):
    result = read(trial / "result.json")
    exc = result.get("exception_info")
    if exc:
        # Harbor can run the verifier even after a provider error or agent timeout.
        start = (result.get("verifier") or {}).get("started_at")
        if start and exc.get("occurred_at"):
            if datetime.fromisoformat(exc["occurred_at"]) <= datetime.fromisoformat(start):
                return "agent_error", {}
        elif "Verifier" not in exc["exception_type"]:
            return "agent_error", {}
    skill = source(trial, task)
    if not skill.is_file():
        return "missing_skill", {}
    if not skill.resolve().is_relative_to(trial.resolve()) or not trial.resolve().is_relative_to(
        trial.parent.resolve()
    ):
        return "unresolved", {}
    try:
        data = read(trial / "verifier/details.json")
    except (FileNotFoundError, json.JSONDecodeError):
        return "retry", {}
    if data.get("task") != task or data.get("split") != "val_seeds":
        return "unresolved", {}
    if data.get("reason") in {"stage0_compliance_failed", "skill_task_mismatch"}:
        return "rejected", {}
    result = data.get("result") or {}
    runs = result.get("runs", [])
    if (
        data.get("reason") == "evaluation_exception"
        or [r.get("seed") for r in runs] != seeds
        or result.get("score") is None
        or any("ok" not in r for r in runs)
    ):
        return "retry", {}
    digest = hashlib.sha256(skill.read_bytes()).hexdigest()
    if data.get("engine") != "python" or any(r.get("source_sha256_12") != digest[:12] for r in runs):
        return "unresolved", {}
    return "graded", {
        "score": result["score"],
        "seeds": len(runs),
        "passes": sum(bool(r["ok"]) for r in runs),
        "sha256": digest,
    }


def reconcile(job, task, seeds, launch, attempted=None):
    """Only the first complete retry is admissible, even when it scores zero."""
    trials = list(job.glob("*__*/result.json"))
    row = {
        "job": job.name,
        "task": task,
        "status": "unresolved",
        "score": None,
        "seeds": 0,
        "passes": 0,
    }
    if len(trials) != 1:
        return row
    original = trials[0].parent
    status, grade = classify(original, task, seeds)
    if status != "retry":
        if status in {"missing_skill", "rejected"}:
            row["score"] = 0.0
        return dict(row, status=status, **grade)
    for prefix in ("regrade_", "regrade2_"):
        replay = job.with_name(prefix + job.name)
        if not replay.exists():
            if not launch:
                return dict(row, status="retry")
            # CLI preflight can fail before creating a job. Bound attempts across watch ticks.
            if attempted is not None:
                if replay in attempted:
                    continue
                attempted.add(replay)
            launch(job, task, replay)
            if not replay.exists():
                continue
        row["regrade"] = replay.name
        receipts = list(replay.glob("*__*/result.json"))
        if (
            not receipts
            and (replay / "result.json").exists()
            and read(replay / "result.json").get("finished_at")
        ):
            continue
        if len(receipts) != 1:
            return row
        trial = receipts[0].parent
        origins = read(replay / "config.json")["source_jobs"]
        if (
            len(origins) != 1
            or origins[0].get("action") != "regrade"
            or origins[0].get("job_id") != read(job / "result.json")["id"]
        ):
            return row
        if not read(trial / "result.json").get("finished_at"):
            return row
        status, grade = classify(trial, task, seeds)
        if status in {"retry", "agent_error"}:
            continue
        if status not in {"graded", "rejected"}:
            return row
        original_bytes = source(original, task).read_bytes()
        if original_bytes != source(trial, task).read_bytes():
            return row
        if status == "rejected":
            return dict(
                row,
                status=status,
                score=0.0,
                sha256=hashlib.sha256(original_bytes).hexdigest(),
            )
        return dict(row, status="regraded", **grade)
    return row


def read_plan(batch: Path, watch_pid: int | None) -> dict:
    """The watcher can start while the matrix is still checking the provider."""
    plan = batch / "plan.json"
    while watch_pid and not plan.exists() and Path(f"/proc/{watch_pid}").exists():
        time.sleep(0.25)
    return read(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Matrix directory with plan.json and audit.json")
    parser.add_argument("--image-id", required=True, help="Frozen verifier image ID")
    parser.add_argument("--watch-pid", type=int, help="Continue until this matrix runner exits")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    batch = args.batch.resolve()
    plan = read_plan(batch, args.watch_pid)
    split = load_verified_splits()
    seeds = split["splits"]["val_seeds"]
    jobs = REPO_ROOT / "results/harbor_jobs"

    def launch(job, task, target):
        image = subprocess.check_output(
            [
                "docker",
                "image",
                "inspect",
                "autotem-harbor-verifier:latest",
                "--format",
                "{{.Id}}",
            ],
            text=True,
        ).strip()
        if image != args.image_id:
            raise RuntimeError("Verifier image changed since the batch started")
        logs = batch / "regrades"
        logs.mkdir(exist_ok=True)
        print("Regrading", job.name, "as", target.name, flush=True)
        with (logs / f"{target.name}.log").open("a") as log:
            process = subprocess.run(
                [
                    "harbor",
                    "job",
                    "regrade",
                    str(job),
                    "--task-path",
                    str(REPO_ROOT / "harbor_tasks" / task),
                    "--jobs-dir",
                    str(jobs),
                    "--job-name",
                    target.name,
                ],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        if process.returncode:
            print("Harbor regrade failed", target.name, process.returncode, flush=True)

    attempted = set()
    previous = None
    while True:
        running = args.watch_pid and Path(f"/proc/{args.watch_pid}").exists()
        raw = batch / "audit.json"
        if not raw.exists() and running:
            time.sleep(10)
            continue
        done = read(raw)["exit_codes"]
        rows = []
        for name, model, task in plan["jobs"]:
            if name not in done:
                continue
            if Path(name).name != name or name in {"", ".."} or task not in split["official_tasks"]:
                raise ValueError("Unexpected job name or task")
            try:
                row = reconcile(
                    jobs / name,
                    task,
                    seeds,
                    None if args.dry_run else launch,
                    attempted,
                )
            except (
                OSError,
                ValueError,
                KeyError,
                subprocess.CalledProcessError,
            ) as exc:
                print(name, str(exc), flush=True)
                row = {
                    "job": name,
                    "task": task,
                    "status": "unresolved",
                    "score": None,
                    "seeds": 0,
                    "passes": 0,
                }
            rows.append(dict(row, model=model))
        counts = Counter(r["status"] for r in rows)
        totals = {k: sum(r[k] for r in rows) for k in ("seeds", "passes")}
        complete = len(rows) == len(plan["jobs"]) and all(r["score"] is not None for r in rows)
        report = {
            "expected": len(plan["jobs"]),
            "finished": len(rows),
            "complete": complete,
            "counts": counts,
            "totals": totals,
            "trials": rows,
        }
        if not args.dry_run and report != previous:
            tmp = batch / "reconciled.tmp"
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(batch / "reconciled.json")
        if report != previous:
            print(len(rows), dict(counts), totals, flush=True)
        if not running or args.dry_run or len(rows) == len(plan["jobs"]):
            return int(
                not args.dry_run
                and (
                    counts["unresolved"] > 0
                    or counts["retry"] > 0
                    or (bool(args.watch_pid) and not complete)
                )
            )
        previous = report
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
