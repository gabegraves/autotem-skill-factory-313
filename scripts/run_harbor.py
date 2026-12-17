"""One-command Harbor 0.28.0 launcher for Challenge 3.13 tasks.

Examples:
  # Verify Harbor plumbing with pre-launch upstream starter (oracle) & empty agent (nop):
  .venv/bin/python scripts/run_harbor.py --agent nop --tasks tem_autofocus
  .venv/bin/python scripts/run_harbor.py --agent oracle --tasks tem_autofocus

  # Tue 10:00 AM ET — Run $0 Codex OAuth via local loopback proxy across all 5 tasks:
  .venv/bin/python scripts/run_harbor.py \
      --codex-oauth --api-base http://127.0.0.1:8787/v1 \
      --n-concurrent 5 --promote-dir skills/

  # Local vLLM / OpenAI-compatible endpoint:
  OPENAI_API_KEY=local-vllm .venv/bin/python scripts/run_harbor.py \
      --agent terminus-2 --model openai/qwen --api-base http://127.0.0.1:8262/v1 \
      --n-concurrent 5
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from autotem.harbor_audit import audit_jobs
from autotem.harbor_subscription import is_loopback_url
from autotem.paths import REPO_ROOT, get_git_sha, load_verified_splits

CODEX_TERMINUS_AGENT = "autotem.harbor_codex_terminus:CodexTerminus"


def _is_terminus_agent(agent: str) -> bool:
    low = agent.lower()
    return low == "terminus-2" or "terminus" in low


def _check_tcp_reachable(url: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, f"{host}:{port}"
    except OSError as exc:
        return False, f"{host}:{port} ({exc})"


def _inspect_job_health(job_dir: Path, expected_trials: int) -> tuple[bool, list[str]]:
    """Inspect Harbor job result.json and return (healthy, error_reasons)."""
    reasons: list[str] = []
    res_path = job_dir / "result.json"
    if not res_path.is_file():
        return False, [f"Missing Harbor job result file: {res_path}"]
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Unreadable job result.json: {exc}"]

    stats = data.get("stats") or {}
    n_errored = int(stats.get("n_errored_trials", 0) or 0)
    n_completed = int(stats.get("n_completed_trials", 0) or 0)
    n_total = int(data.get("n_total_trials", expected_trials) or expected_trials)
    if n_errored > 0:
        reasons.append(f"{n_errored} trial(s) errored (see {job_dir}/*/result.json)")
    if n_completed < expected_trials:
        reasons.append(f"Only {n_completed}/{expected_trials} expected trials completed (n_total={n_total})")
    return len(reasons) == 0, reasons


def _promote_from_job(job_dir: Path, promote_dir: Path) -> list[str]:
    """Promote only the single highest-scoring valid skill per task, preserving better incumbents."""
    promote_dir.mkdir(parents=True, exist_ok=True)
    best_by_task: dict[str, tuple[float, Path, dict]] = {}

    for details_path in sorted(job_dir.rglob("verifier/details.json")):
        try:
            details = json.loads(details_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not details.get("compliance_ok", False):
            continue
        task = details.get("task")
        res = details.get("result") or {}
        score = float(res.get("score", 0.0) or 0.0)
        if not task or score <= 0.0:
            continue

        trial_dir = details_path.parent.parent
        trial_res_path = trial_dir / "result.json"
        if trial_res_path.is_file():
            try:
                tr = json.loads(trial_res_path.read_text(encoding="utf-8"))
                if tr.get("exception_info"):
                    continue
            except Exception:
                continue

        candidates = list(trial_dir.rglob(f"skills/{task}.py"))
        if not candidates:
            continue
        prev = best_by_task.get(task)
        if prev is None or score > prev[0]:
            best_by_task[task] = (score, candidates[0], details)

    promoted: list[str] = []
    git_sha = get_git_sha()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for task in sorted(best_by_task):
        score, src, details = best_by_task[task]
        dst = promote_dir / f"{task}.py"
        meta_path = promote_dir / f".{task}.promotion.json"
        incumbent_score = -1.0
        if dst.exists() and meta_path.exists():
            try:
                incumbent_score = float(json.loads(meta_path.read_text(encoding="utf-8")).get("val_score", -1.0))
            except Exception:
                incumbent_score = -1.0
        if score <= incumbent_score:
            continue
        shutil.copy2(src, dst)
        meta_path.write_text(
            json.dumps(
                {
                    "task": task,
                    "val_score": score,
                    "split": details.get("split", "val_seeds"),
                    "source_job": job_dir.name,
                    "git_sha": git_sha,
                    "timestamp_utc": ts,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        promoted.append(f"{task} (val_score={score:.4f}) -> {dst}")
    return promoted


def main(argv: list[str] | None = None) -> None:
    splits = load_verified_splits()
    official_tasks = list(splits["official_tasks"])

    ap = argparse.ArgumentParser(description="Run Challenge 3.13 tasks through Harbor 0.28.0.")
    ap.add_argument("--agent", "-a", default="terminus-2")
    ap.add_argument("--model", "-m", default=None)
    ap.add_argument(
        "--codex-oauth",
        action="store_true",
        help="Use portable $0 Codex OAuth adapter (CodexTerminus + local loopback proxy; never public api.openai.com).",
    )
    ap.add_argument("--api-base", default=None, help="OpenAI-compatible api_base for Terminus or VLM agents")
    ap.add_argument("--ak", action="append", default=[], help="Extra Harbor agent kwarg (--ak key=value)")
    ap.add_argument("--tasks", nargs="+", default=official_tasks)
    ap.add_argument("--n-concurrent", "-n", type=int, default=3)
    ap.add_argument("--n-samples", "-k", type=int, default=1)
    ap.add_argument("--jobs-dir", default=str(REPO_ROOT / "results" / "harbor_jobs"))
    ap.add_argument("--job-name", default=None)
    ap.add_argument("--promote-dir", default=None, help="Optional dir to copy highest-scoring validated skills into")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed straight to `harbor run`")
    args = ap.parse_args(argv)

    unknown = [t for t in args.tasks if t not in official_tasks]
    if unknown:
        print(f"Unknown task(s): {unknown}. Valid tasks: {official_tasks}", file=sys.stderr)
        sys.exit(2)

    harbor_bin = shutil.which("harbor")
    if not harbor_bin:
        print("`harbor` CLI not found in PATH.", file=sys.stderr)
        sys.exit(2)

    tasks_root = REPO_ROOT / "harbor_tasks"
    if not tasks_root.exists():
        print("harbor_tasks/ missing. Run ./scripts/build_harbor_images.sh first.", file=sys.stderr)
        sys.exit(2)

    agent = args.agent
    model = args.model
    api_base = args.api_base
    is_dry_run = any(flag == "--dry-run" or flag.startswith("--dry-run=") for flag in args.extra_arg)

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)

    if args.codex_oauth:
        if agent == "terminus-2":
            agent = CODEX_TERMINUS_AGENT
        if not model:
            model = "openai/gpt-6.3-astra"
        if not api_base:
            api_base = os.environ.get("AUTOTEM_CODEX_PROXY_URL", "http://127.0.0.1:8787/v1")
        if not is_loopback_url(api_base):
            print(
                f"Refusing --codex-oauth with non-loopback api_base={api_base!r}. "
                "Start the local Codex subscription proxy on 127.0.0.1 first.",
                file=sys.stderr,
            )
            sys.exit(2)
        env.setdefault("OPENAI_API_KEY", "autotem-codex-sub")
        if not is_dry_run:
            ok, detail = _check_tcp_reachable(api_base)
            if not ok:
                print(
                    f"Local Codex OAuth proxy is not reachable at {detail}. "
                    "Start your local codex_proxy on that loopback port before launching.",
                    file=sys.stderr,
                )
                sys.exit(2)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    job_name = args.job_name or f"autotem_{agent.split(':')[-1]}_{ts}"

    cmd = [
        harbor_bin,
        "run",
        "--jobs-dir",
        args.jobs_dir,
        "--job-name",
        job_name,
        "--agent",
        agent,
        "--n-concurrent",
        str(args.n_concurrent),
        "--n-samples",
        str(args.n_samples),
        "--yes",
    ]
    if len(args.tasks) == 1:
        cmd.extend(["-p", str(tasks_root / args.tasks[0])])
    else:
        cmd.extend(["-p", str(tasks_root)])
        for t in args.tasks:
            cmd.extend(["-i", t])

    if model:
        cmd.extend(["-m", model])
    if _is_terminus_agent(agent):
        cmd.extend(["--ak", "record_terminal_session=false"])
        if api_base:
            cmd.extend(["--ak", f"api_base={api_base}"])
    elif api_base:
        cmd.extend(["--ak", f"api_base={api_base}"])
    for ak in args.ak:
        cmd.extend(["--ak", ak])
    cmd.extend(args.extra_arg)

    print("Running:", " ".join(cmd), flush=True)
    job_dir = Path(args.jobs_dir) / job_name
    try:
        rc = subprocess.run(cmd, env=env, check=False).returncode
    finally:
        # Record partial and failed attempts too. Leave Harbor scores unchanged.
        if not is_dry_run and agent not in {"oracle", "nop"} and job_dir.is_dir():
            report = audit_jobs([job_dir])
            report["expected_trials"] = len(args.tasks) * args.n_samples
            if report["totals"]["trials"] != report["expected_trials"]:
                report["complete"] = False
            (job_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"Audit complete={report['complete']}", json.dumps(report["totals"]), flush=True)

    if is_dry_run:
        sys.exit(rc)

    expected_trials = len(args.tasks) * int(args.n_samples)
    if rc != 0:
        print(f"Harbor exited rc={rc}; skipping skill promotion.", file=sys.stderr)
        sys.exit(rc)

    healthy, reasons = _inspect_job_health(job_dir, expected_trials=expected_trials)
    if not healthy:
        print("Harbor job finished with infrastructure/trial errors; skipping skill promotion:", file=sys.stderr)
        for reason in reasons:
            print(f"  - {reason}", file=sys.stderr)
        sys.exit(1)

    if args.promote_dir and job_dir.exists():
        promoted = _promote_from_job(job_dir, Path(args.promote_dir))
        if promoted:
            print("\nPromoted highest-scoring validated skills:")
            for line in promoted:
                print(f"  - {line}")
    sys.exit(0)


if __name__ == "__main__":
    main()
