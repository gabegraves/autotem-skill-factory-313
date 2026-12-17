"""Run the four-model comparison on subscriptions, with one independent job per attempt."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from autotem.harbor_audit import audit_jobs
from autotem.harbor_subscription import is_loopback_url
from autotem.paths import REPO_ROOT, get_git_sha, load_verified_splits

MODELS = (
    "openai/gpt-6.3-astra",
    "openai/gpt-6.2-sol",
    "anthropic/claude-fable-5-2",
    "anthropic/claude-opus-5-5",
)
JOBS = REPO_ROOT / "results" / "harbor_jobs"


def schedule(prefix, tasks):
    # Rotate the starting task across models and repeats to spread host load.
    for repeat in range(3):
        for offset in range(len(tasks)):
            for i, model in enumerate(MODELS):
                task = tasks[(i + repeat + offset) % len(tasks)]
                name = f"{prefix}_{model.split('/')[-1]}_{task}_r{repeat + 1}"
                yield name, model, task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--api-base", required=True, help="Local Codex subscription endpoint")
    official = load_verified_splits()["official_tasks"]
    parser.add_argument("--tasks", nargs="+", choices=official, default=official)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.prefix.isidentifier():
        parser.error("use letters, digits and underscores in the run prefix")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("select each task once")
    jobs = list(schedule(args.prefix, args.tasks))
    plan = {"commit": get_git_sha(), "jobs": jobs, "repeats": 3, "budget_seconds": 840, "turns": 25}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if not is_loopback_url(args.api_base):
        parser.error("use the local subscription endpoint")
    with urllib.request.urlopen(args.api_base.rstrip("/") + "/models", timeout=5) as resp:
        available = {entry["id"] for entry in json.load(resp)["data"]}
    required = {m.split("/")[1] for m in MODELS if m.startswith("openai/")}
    if required - available:
        parser.error(f"endpoint lacks requested models: {sorted(required - available)}")
    out = REPO_ROOT / "results" / "tmp" / args.prefix
    if any((JOBS / name).exists() for name, _, _ in jobs):
        parser.error("choose a fresh prefix so existing trials stay intact")
    out.mkdir(parents=True)
    tmp = out / "plan.tmp"
    tmp.write_text(json.dumps(plan, indent=2) + "\n")
    tmp.replace(out / "plan.json")

    def run(job):
        name, model, task = job
        cmd = [
            sys.executable,
            "scripts/run_harbor.py",
            "--agent",
            "autotem.harbor_vlm_agent:VLMTemAgent",
            "--job-name",
            name,
            "--tasks",
            task,
            "--model",
            model,
            "--n-concurrent",
            "1",
            "--ak",
            "transport=subscription",
            "--ak",
            "reasoning_effort=high",
            "--ak",
            "max_turns=25",
            "--ak",
            "wall_timeout_sec=840",
            "--extra-arg=--force-build",
            "--extra-arg=--max-retries=0",
        ]
        if model.startswith("openai/"):
            cmd.extend(["--api-base", args.api_base])
        print("Starting", name, flush=True)
        with (out / f"{name}.log").open("w") as log:
            return subprocess.run(
                cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode

    completed = {}
    # One queue per provider model. A slow trial cannot cause a second concurrent
    # request for the same subscription model.
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        queues = [iter(jobs[i :: len(MODELS)]) for i in range(len(MODELS))]
        pending = {}

        def submit(queue):
            job = next(queue, None)
            if job:
                pending[pool.submit(run, job)] = (queue, job[0])

        for queue in queues:
            submit(queue)
        while pending:
            future = next(as_completed(pending))
            queue, name = pending.pop(future)
            completed[name] = future.result()
            report = audit_jobs([JOBS / j for j in completed])
            report.update(expected_trials=len(jobs), exit_codes=completed)
            report["complete"] &= len(completed) == len(jobs) and not any(completed.values())
            tmp = out / "audit.tmp"
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(out / "audit.json")
            print(f"{len(completed)}/{len(jobs)} {name} rc={completed[name]}", report["totals"], flush=True)
            submit(queue)
    return int(any(completed.values()))


if __name__ == "__main__":
    sys.exit(main())
