"""Separate-container Harbor verifier grader for Challenge 3.13 skills.

Reads `/app/skills/<task>.py` (collected from the agent container via Harbor `artifacts`),
enforces Stage-0 AST compliance, runs `evaluate_parallel` behind `MicroscopeProxy` on
held-out `val_seeds` (never exposed to the agent), and writes Harbor's:
  - /logs/verifier/reward.txt    (scalar Challenge 3.13 score)
  - /logs/verifier/reward.json   (flat numeric metrics only, per Harbor 0.28.0 parser)
  - /logs/verifier/details.json  (full per-seed receipt)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from .compliance import check_skill_source
from .parallel import evaluate_parallel
from .paths import load_verified_splits


def _write_outputs(
    out_dir: Path,
    *,
    reward: float,
    success_rate: float,
    pass_all_seeds: bool,
    mean_seconds: float,
    compliance_ok: bool,
    details: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    reward_f = float(reward)
    (out_dir / "reward.txt").write_text(f"{reward_f:.6f}\n", encoding="utf-8")
    (out_dir / "reward.json").write_text(
        json.dumps(
            {
                "reward": round(reward_f, 6),
                "success_rate": round(float(success_rate), 6),
                "pass_all_seeds": 1 if pass_all_seeds else 0,
                "mean_seconds": round(float(mean_seconds), 4),
                "compliance_ok": 1 if compliance_ok else 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "details.json").write_text(
        json.dumps(details, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> None:
    splits = load_verified_splits()
    ap = argparse.ArgumentParser(description="Grade a Harbor skill artifact on held-out seeds.")
    ap.add_argument("--task", required=True)
    ap.add_argument("--skill-path", default=None)
    ap.add_argument("--split", default=os.environ.get("AUTOTEM_VERIFIER_SPLIT", "val_seeds"))
    ap.add_argument("--engine", choices=["python", "chrome"], default=os.environ.get("AUTOTEM_VERIFIER_ENGINE", "python"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("AUTOTEM_VERIFIER_WORKERS", "3")))
    ap.add_argument("--out-dir", default="/logs/verifier")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    skill_path = Path(args.skill_path) if args.skill_path else Path(f"/app/skills/{args.task}.py")

    if not skill_path.is_file():
        _write_outputs(
            out_dir,
            reward=0.0,
            success_rate=0.0,
            pass_all_seeds=False,
            mean_seconds=0.0,
            compliance_ok=False,
            details={
                "task": args.task,
                "split": args.split,
                "reason": "missing_skill_file",
                "expected_path": str(skill_path),
            },
        )
        print(f"[harbor_grade] missing skill file: {skill_path} -> reward=0.0", flush=True)
        return

    code = skill_path.read_text(encoding="utf-8")
    comp = check_skill_source(code, expected_task=args.task)
    if not comp.ok:
        _write_outputs(
            out_dir,
            reward=0.0,
            success_rate=0.0,
            pass_all_seeds=False,
            mean_seconds=0.0,
            compliance_ok=False,
            details={
                "task": args.task,
                "split": args.split,
                "compliance_ok": False,
                "reason": "stage0_compliance_failed",
                "violations": comp.violations,
            },
        )
        print(f"[harbor_grade] compliance failed: {comp.violations} -> reward=0.0", flush=True)
        return

    seeds = [int(s) for s in splits["splits"][args.split]]
    try:
        with tempfile.TemporaryDirectory(prefix="autotem_verify_") as td:
            skill_dir = Path(td)
            shutil.copy2(skill_path, skill_dir / f"{args.task}.py")
            res = evaluate_parallel(
                skill_dir,
                tasks=[args.task],
                seeds=seeds,
                engine=args.engine,
                workers=max(1, min(args.workers, len(seeds))),
                fresh_twin_per_trial=True,
                enforce_compliance=True,
            )
    except Exception as exc:
        _write_outputs(
            out_dir,
            reward=0.0,
            success_rate=0.0,
            pass_all_seeds=False,
            mean_seconds=0.0,
            compliance_ok=True,
            details={
                "task": args.task,
                "split": args.split,
                "seeds": seeds,
                "engine": args.engine,
                "reason": "evaluation_exception",
                "error": repr(exc),
            },
        )
        print(f"[harbor_grade] evaluation exception: {exc!r} -> reward=0.0", flush=True)
        return

    task_res = res["tasks"][args.task]
    if task_res.get("note") == "no skill":
        _write_outputs(
            out_dir,
            reward=0.0,
            success_rate=0.0,
            pass_all_seeds=False,
            mean_seconds=0.0,
            compliance_ok=False,
            details={
                "task": args.task,
                "split": args.split,
                "seeds": seeds,
                "engine": args.engine,
                "reason": "skill_task_mismatch",
                "result": task_res,
            },
        )
        print(f"[harbor_grade] skill task mismatch for {args.task} -> reward=0.0", flush=True)
        return

    score = float(task_res["score"])
    _write_outputs(
        out_dir,
        reward=score,
        success_rate=float(task_res["success_rate"]),
        pass_all_seeds=bool(task_res["pass_all_seeds"]),
        mean_seconds=float(task_res["mean_seconds"]),
        compliance_ok=True,
        details={
            "task": args.task,
            "split": args.split,
            "seeds": seeds,
            "engine": args.engine,
            "compliance_ok": True,
            "total_wall_seconds": res["total_wall_seconds"],
            "result": task_res,
        },
    )
    print(
        f"[harbor_grade] task={args.task} split={args.split} engine={args.engine} "
        f"score={score:.4f} sr={task_res['success_rate']:.3f} mean_s={task_res['mean_seconds']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
