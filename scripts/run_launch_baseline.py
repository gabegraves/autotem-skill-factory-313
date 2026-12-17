"""One-shot baseline for the five Challenge 3.13 tasks.

Each new request appends a record to attempts.jsonl, including failures.
The generation.json snapshot contains the latest selected draft for each task.

Generates 1 clean unmodified draft per task in parallel (using codex / claude-cli / credits),
saves exact prompt & code hashes, runs Stage-0 compliance + parallel multi-port evaluation
across dev_seeds (6/6 particle coverage), and writes a counted failure taxonomy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from autotem.compliance import check_skill_source
from autotem.factory import extract_python_block
from autotem.llm_adapters import build_llm_adapter
from autotem.parallel import evaluate_parallel
from autotem.paths import REPO_ROOT, get_git_sha, load_verified_splits
from autotem.prompts.templates import build_oneshot_prompt


def main(argv: list[str] | None = None) -> None:
    splits = load_verified_splits()
    git_sha = get_git_sha()
    ap = argparse.ArgumentParser(description="Run parallel 1-shot baseline across Challenge 3.13 tasks.")
    ap.add_argument("--provider", choices=["codex", "claude-cli", "credits"], default="codex")
    ap.add_argument("--model", help="Optional model override for chosen provider.")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--tasks", nargs="*", default=list(splits["official_tasks"]))
    ap.add_argument("--split", choices=list(splits["splits"].keys()), default="dev_seeds")
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--workers", type=int, default=12, help="Parallel TEM twin workers.")
    ap.add_argument("--timeout", type=int, default=900, help="Per-call LLM timeout in seconds.")
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse already-generated skill files in --run-name instead of re-generating them.",
    )
    ap.add_argument("--run-name", help="Output folder name under results/baselines/.")
    args = ap.parse_args(argv)

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_name = args.run_name or f"oneshot_{args.provider}_{ts}"
    out_dir = REPO_ROOT / "results" / "baselines" / run_name
    skills_dir = out_dir / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)

    llm = build_llm_adapter(args.provider, model=args.model, effort=args.effort, timeout_s=args.timeout)

    existing_gen: dict[str, dict[str, Any]] = {}
    gen_path = out_dir / "generation.json"
    if args.skip_existing and gen_path.exists():
        for rec in json.loads(gen_path.read_text(encoding="utf-8")):
            t_name = rec.get("task")
            if t_name and not rec.get("error") and (skills_dir / f"{t_name}.py").exists():
                existing_gen[str(t_name)] = rec

    def _gen_one(task: str) -> dict[str, Any]:
        prompt = build_oneshot_prompt(task)
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            reply = llm(prompt)
        except Exception as exc:  # noqa: BLE001 - record provider failures per task, then continue the batch.
            return {
                "task": task,
                "timestamp_utc": now_utc,
                "git_sha": git_sha,
                "llm_calls": 1,
                "model": f"{args.provider}:{args.model or 'cli-default'}",
                "prompt_sha12": prompt_sha,
                "stage0_ok": False,
                "error": type(exc).__name__,
            }
        code = extract_python_block(reply.text)
        dest = skills_dir / f"{task}.py"
        dest.write_text(code, encoding="utf-8")
        comp = check_skill_source(code, path=str(dest), expected_task=task)
        return {
            "task": task,
            "timestamp_utc": now_utc,
            "git_sha": git_sha,
            "llm_calls": 1,
            "model": reply.model,
            "prompt_sha12": prompt_sha,
            "code_sha12": hashlib.sha256(code.encode("utf-8")).hexdigest()[:12],
            "latency_s": reply.latency_s,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "stage0_ok": comp.ok,
            "violations": comp.violations,
            "skill_path": str(dest),
        }

    tasks_to_gen = [t for t in args.tasks if t not in existing_gen]
    gen_records: list[dict[str, Any]] = [existing_gen[t] for t in args.tasks if t in existing_gen]
    if existing_gen:
        print(f"Reusing {len(gen_records)} existing draft(s): {[r['task'] for r in gen_records]}", flush=True)
    if tasks_to_gen:
        print(f"Generating {len(tasks_to_gen)} one-shot draft(s) in parallel via {args.provider}...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks_to_gen)) as pool:
            futs = [pool.submit(_gen_one, t) for t in tasks_to_gen]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                # Record actual requests only. Cached drafts do not incur a second call.
                attempt = {k: v for k, v in rec.items() if k not in ("skill_path", "violations")}
                with (out_dir / "attempts.jsonl").open("a", encoding="utf-8") as history:
                    history.write(json.dumps({**attempt, "timeout_s": args.timeout}) + "\n")
                gen_records.append(rec)
                if rec.get("error"):
                    print(f"  [GEN ERROR] {rec['task']:20s} {rec['error']}", flush=True)
                else:
                    print(
                        f"  [GEN] {rec['task']:20s} stage0={'OK' if rec['stage0_ok'] else 'FAIL'} "
                        f"{rec['latency_s']:5.1f}s in={rec['input_tokens']} out={rec['output_tokens']}",
                        flush=True,
                    )

    (out_dir / "generation.json").write_text(
        json.dumps(gen_records, indent=2), encoding="utf-8"
    )
    if all(r.get("error") for r in gen_records):
        raise SystemExit(1)

    seeds = list(splits["splits"][args.split])
    print(f"\nEvaluating all {len(args.tasks)} drafts across {len(seeds)} seeds with {args.workers} parallel twins...", flush=True)
    eval_rep = evaluate_parallel(
        skills_path=skills_dir,
        seeds=seeds,
        tasks=args.tasks,
        engine=args.engine,
        mode="isolated",
        workers=args.workers,
        out_path=out_dir / "eval.json",
        split_name=args.split,
    )

    print(
        f"\nBASELINE DONE -> {out_dir}\n"
        f"  official_5task_score={eval_rep['official_5task_score']:.4f} "
        f"pass^k={eval_rep['tasks_passing_all_seeds']}/{len(args.tasks)} "
        f"wall={eval_rep['total_wall_seconds']:.1f}s speedup={eval_rep['effective_parallel_speedup']:.2f}x"
    )


if __name__ == "__main__":
    main()
