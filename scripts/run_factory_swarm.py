"""Parallel multi-task bounded Skill Factory launcher for Challenge 3.13.

Example for three parallel tasks, with candidates saved under the run directory.
    .venv/bin/python scripts/run_factory_swarm.py \
      --provider codex --tasks tem_autofocus eucentric_height center_c2_aperture \
      --workers-per-task 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autotem.factory import FactoryConfig, run_factory_for_task
from autotem.llm_adapters import build_llm_adapter, build_vision_adapter
from autotem.paths import REPO_ROOT, load_verified_splits


def main(argv: list[str] | None = None) -> None:
    splits = load_verified_splits()
    ap = argparse.ArgumentParser(description="Run bounded AutoTEM Skill Factory across tasks in parallel.")
    ap.add_argument("--provider", choices=["codex", "claude-cli", "credits"], default="codex")
    ap.add_argument("--model")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--tasks", nargs="+", default=list(splits["cold_task_factory_split"]["factory_development_tasks"]))
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--workers-per-task", type=int, default=6)
    ap.add_argument("--max-repairs", type=int, default=2)
    ap.add_argument("--max-escalations", type=int, default=1)
    ap.add_argument("--promote-dir", type=Path, help="Candidate output directory (default: <run>/candidates)")
    ap.add_argument(
        "--seed-from-baseline",
        help="Optional results/baselines/<run_name> folder to seed repair directly from saved 1-shot drafts and eval diagnostics (skips round 0).",
    )
    ap.add_argument(
        "--image-analyst",
        choices=["none", "auto", "t3-neon", "agy", "codex-vision"],
        default="none",
        help="Optional multimodal micrograph analyst for failure-frame PNG panels (auto tries T3 Neon -> agy -> codex exec -i).",
    )
    ap.add_argument("--image-analyst-model", default="gemini-4-neon")
    ap.add_argument(
        "--failure-analyst",
        choices=["none", "claude-cli", "codex", "credits"],
        default="none",
        help="Optional opposite-family failure analyst & PhysHow experience-note extractor (e.g. claude-cli with claude-fable-5-2).",
    )
    ap.add_argument("--failure-analyst-model", default="claude-fable-5-2")
    ap.add_argument("--failure-analyst-effort", default="high")
    ap.add_argument("--capture-failure-frames", action="store_true", help="Render BM-Ceta failure PNG panels on failed trials.")
    ap.add_argument("--experience-bank", help="Shared JSON path for validation-gated PhysHow experience notes.")
    ap.add_argument("--validate-on-val", action="store_true", help="Evaluate best dev winner on local val_seeds and gate experience notes.")
    ap.add_argument("--speed-target", type=float, default=None, help="Optional EvoSkill speed-polish target (mean seconds) once 100% dev pass is reached.")
    ap.add_argument("--seed-visual-report", help="Optional pre-generated Gemini 4 Neon visual report markdown for the first repair round.")
    ap.add_argument("--physics-guidance-file", help="Optional skill-safe experimental guidance markdown injected into prompts.")
    ap.add_argument("--run-name")
    args = ap.parse_args(argv)

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_name = args.run_name or f"factory_{args.provider}_{ts}"
    run_root = REPO_ROOT / "results" / "factory" / run_name
    run_root.mkdir(parents=True, exist_ok=True)

    llm = build_llm_adapter(args.provider, model=args.model, effort=args.effort)
    image_analyst = build_vision_adapter(
        args.image_analyst,
        model=args.image_analyst_model,
        effort="high",
        fallback_codex_model=args.model,
    )
    failure_analyst = (
        build_llm_adapter(
            args.failure_analyst,
            model=args.failure_analyst_model,
            effort=args.failure_analyst_effort,
        )
        if args.failure_analyst != "none"
        else None
    )
    exp_bank_path = Path(args.experience_bank) if args.experience_bank else (run_root / "experience_notes.json")
    physics_hint = Path(args.physics_guidance_file).read_text(encoding="utf-8") if args.physics_guidance_file else ""

    def _run_task(task: str) -> dict[str, Any]:
        cfg = FactoryConfig(
            task=task,
            out_dir=run_root / task,
            engine=args.engine,
            max_repairs=args.max_repairs,
            max_premise_escalations=args.max_escalations,
            workers=args.workers_per_task,
            physics_hint=physics_hint,
            promote_dir=args.promote_dir or run_root / "candidates",
            seed_from_baseline=Path(args.seed_from_baseline) if args.seed_from_baseline else None,
            capture_failure_frames=bool(args.capture_failure_frames or args.image_analyst != "none"),
            experience_bank_path=exp_bank_path,
            validate_on_val=bool(args.validate_on_val),
            speed_target_seconds=args.speed_target,
            seed_visual_report_path=Path(args.seed_visual_report) if args.seed_visual_report else None,
        )
        return run_factory_for_task(
            cfg,
            llm,
            image_analyst=image_analyst,
            failure_analyst=failure_analyst,
        )

    print(
        f"Launching parallel factory for {args.tasks} "
        f"({args.workers_per_task} twins/task = {len(args.tasks)*args.workers_per_task} max twins)...",
        flush=True,
    )
    summaries: list[dict[str, Any]] = []
    any_error = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.tasks)) as pool:
        futs = {pool.submit(_run_task, t): t for t in args.tasks}
        for fut in concurrent.futures.as_completed(futs):
            task_name = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001 - keep results from the other concurrent tasks.
                any_error = True
                res = {
                    "task": task_name,
                    "error": repr(exc),
                    "best_dev_score": None,
                    "promoted_path": None,
                }
                print(f"  [FACTORY ERROR] {task_name:20s} {exc!r}", flush=True)
            else:
                score_txt = f"{res['best_dev_score']:.4f}" if res["best_dev_score"] is not None else "None"
                print(
                    f"  [FACTORY DONE] {res['task']:20s} best_dev={score_txt} "
                    f"llm_calls={res['total_llm_calls']} twin_s={res['total_twin_seconds']:.1f}s "
                    f"promoted={res['promoted_path']}",
                    flush=True,
                )
            summaries.append(res)

    summary_path = run_root / "swarm_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, default=float), encoding="utf-8")
    print(f"\nSwarm summary saved to {summary_path}")
    if any_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
