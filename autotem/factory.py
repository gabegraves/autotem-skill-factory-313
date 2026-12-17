"""Bounded eval-first AI Skill Factory loop with prior-art feedback & optional 3-role specialists.

Design:
- 3-stage evaluation cascade:
    Stage 0: Static AST + MicroscopeProxy compliance check (~10 ms, 0 twin cost)
    Stage 1: Fast smoke gate (smoke_seeds)
    Stage 2: Multi-seed dev generalization suite (dev_seeds, 6/6 particle combos)
- Prior-art upgrades:
    - PhysHow: failure-frame PNG panels + trajectory curves + val-gated physical experience notes
    - EvoSkill: (pass_rate, mean_seconds) speed-accuracy Pareto archive + optional speed-polish round
    - AutoScriptCopilot / EM-Skills / OpticsLab / CryoAnalysisBench: pilot calibration, backtracking,
      and orthogonal physical checks wired into diagnosis and repair prompts
- Optional 3-role specialist frontier hooks (delivered skills remain 100% zero-LLM):
    - Coder / Repair Synthesizer (`llm_fn`, e.g. gpt-6.3-astra high)
    - Multimodal Micrograph Analyst (`image_analyst`, e.g. gemini-4-neon / codex exec -i fallback)
    - Opposite-Family Failure Analyst & Experience-Note Extractor (`failure_analyst`, e.g. claude-fable-5-2 high)
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .compliance import check_skill_source
from .diagnostics import (
    ExperienceBank,
    classify_failure_modes,
    extract_trajectory_summary,
)
from .evaluator import _official_task_score
from .parallel import evaluate_parallel
from .pareto import ParetoArchive
from .paths import get_git_sha, load_verified_splits
from .prompts.templates import (
    build_failure_analyst_prompt,
    build_image_analyst_prompt,
    build_oneshot_prompt,
    build_repair_prompt,
)
from .twin_manager import EngineMode

CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_block(response_text: str) -> str:
    """Extract the first fenced Python code block from an LLM response."""
    m = CODE_FENCE_RE.search(response_text)
    if m:
        return m.group(1).strip() + "\n"
    return response_text.strip() + "\n"


def _extract_json_dict(response_text: str) -> dict[str, Any] | None:
    m = JSON_FENCE_RE.search(response_text)
    cand = m.group(1).strip() if m else response_text.strip()
    try:
        parsed = json.loads(cand)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


@dataclass
class LLMReply:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


LLMCallable = Callable[[str], LLMReply]
VisionCallable = Callable[[str, list[Path] | None], LLMReply]


@dataclass
class FactoryConfig:
    task: str
    out_dir: Path
    engine: EngineMode = "python"
    max_repairs: int = 2
    max_premise_escalations: int = 1
    workers: int = 6
    physics_hint: str = ""
    promote_dir: Path | None = None
    seed_from_baseline: Path | None = None
    smoke_seeds: list[int] = field(default_factory=list)
    dev_seeds: list[int] = field(default_factory=list)
    val_seeds: list[int] = field(default_factory=list)
    capture_failure_frames: bool = False
    experience_bank_path: Path | None = None
    validate_on_val: bool = False
    speed_target_seconds: float | None = None
    max_speed_rounds: int = 1
    seed_visual_report_path: Path | None = None

    def __post_init__(self) -> None:
        splits = load_verified_splits()["splits"]
        if not self.smoke_seeds:
            self.smoke_seeds = list(splits["smoke_seeds"])
        if not self.dev_seeds:
            self.dev_seeds = list(splits["dev_seeds"])
        if not self.val_seeds:
            self.val_seeds = list(splits.get("val_seeds") or [])


def _collect_failure_tags(task: str, runs: list[dict[str, Any]]) -> list[str]:
    tags: list[str] = []
    for r in runs:
        row_tags = r.get("failure_tags")
        if row_tags is None:
            row_tags = classify_failure_modes(task, r)
            r["failure_tags"] = row_tags
        for t in row_tags:
            if t not in tags:
                tags.append(t)
    return tags


def run_factory_for_task(
    cfg: FactoryConfig,
    llm_fn: LLMCallable,
    *,
    image_analyst: VisionCallable | None = None,
    failure_analyst: LLMCallable | None = None,
) -> dict[str, Any]:
    """Run one bounded synthesis-and-repair episode for a single Challenge 3.13 task."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.out_dir / "factory_log.jsonl"
    frames_root = cfg.out_dir / "failure_frames" if cfg.capture_failure_frames else None
    pareto = ParetoArchive(cfg.out_dir / "pareto_archive.json")
    exp_bank = ExperienceBank(cfg.experience_bank_path or (cfg.out_dir / "experience_notes.json"))
    git_sha = get_git_sha()

    total_llm_calls = 0
    total_specialist_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_twin_seconds = 0.0

    best_score = -1.0
    best_code: str | None = None
    best_attempt_id: str | None = None
    best_code_path: Path | None = None
    best_mean_seconds: float = 0.0
    best_passed_all = False
    baseline_val_score: float | None = None
    attempts_in_order: list[str] = []

    def _append_log(record: dict[str, Any]) -> None:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, default=float) + "\n")

    current_code: str | None = None
    last_diagnostics: list[dict[str, Any]] = []
    consecutive_failures = 0
    start_round = 0
    speed_round_pending = False

    if cfg.seed_from_baseline is not None:
        base_dir = Path(cfg.seed_from_baseline)
        base_skill = base_dir / "skills" / f"{cfg.task}.py"
        base_eval = base_dir / "eval.json"
        if not base_skill.exists():
            raise FileNotFoundError(f"Baseline skill not found: {base_skill}")
        if not base_eval.exists():
            raise FileNotFoundError(f"Baseline eval receipt not found: {base_eval}")

        current_code = base_skill.read_text(encoding="utf-8")
        code_sha = hashlib.sha256(current_code.encode("utf-8")).hexdigest()[:12]
        eval_doc = json.loads(base_eval.read_text(encoding="utf-8"))
        base_runs = list((eval_doc.get("tasks") or {}).get(cfg.task, {}).get("runs") or [])
        base_tags = _collect_failure_tags(cfg.task, base_runs)
        base_score, base_rate, base_mean_t, _ = _official_task_score(base_runs)
        base_passed_all = bool(base_runs) and all(bool(r.get("ok")) for r in base_runs)

        pareto.record(
            attempt_id=f"{cfg.task}_baseline",
            task=cfg.task,
            code_path=base_skill,
            code_sha12=code_sha,
            dev_pass_rate=base_rate,
            dev_mean_seconds=base_mean_t,
            dev_score=base_score,
            passed_all_dev=base_passed_all,
            stage="seed_baseline",
        )

        if base_score > 0.0:
            best_score = base_score
            best_code = current_code
            best_attempt_id = f"{cfg.task}_baseline"
            best_code_path = base_skill
            best_mean_seconds = base_mean_t
            best_passed_all = base_passed_all

        _append_log({
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "attempt_id": f"{cfg.task}_baseline",
            "task": cfg.task,
            "stage": "seed_baseline",
            "baseline_dir": str(base_dir),
            "code_sha12": code_sha,
            "failure_tags": base_tags,
            "twin_seconds": 0.0,
            "dev_pass_rate": round(base_rate, 4),
            "dev_mean_seconds": round(base_mean_t, 3),
            "dev_score": base_score,
            "passed_all_dev": base_passed_all,
        })

        if base_passed_all:
            if cfg.speed_target_seconds is not None and base_mean_t > cfg.speed_target_seconds and cfg.max_speed_rounds > 0:
                speed_round_pending = True
                last_diagnostics = base_runs
                start_round = 1
            else:
                start_round = 1 + cfg.max_repairs + cfg.max_premise_escalations
        else:
            failed_runs = [r for r in base_runs if not r.get("ok")]
            last_diagnostics = failed_runs or base_runs or [
                {"seed": None, "ok": False, "seconds": 0.0, "error": "Baseline eval had no runs."}
            ]
            # If vision analyst is enabled and baseline eval didn't save failure PNGs, capture one smoke seed.
            has_png = any(r.get("failure_panel_png") and Path(str(r["failure_panel_png"])).exists() for r in last_diagnostics)
            if frames_root is not None and image_analyst is not None and not has_png and cfg.smoke_seeds:
                probe_seed = int(failed_runs[0]["seed"]) if failed_runs and failed_runs[0].get("seed") is not None else cfg.smoke_seeds[0]
                probe_dir = frames_root / f"{cfg.task}_baseline"
                probe_rep = evaluate_parallel(
                    skills_path=base_skill,
                    seeds=[probe_seed],
                    tasks=[cfg.task],
                    engine=cfg.engine,
                    mode="isolated",
                    workers=1,
                    split_name="smoke_frame_probe",
                    capture_frames_dir=probe_dir,
                )
                total_twin_seconds += float(probe_rep["total_wall_seconds"])
                probe_runs = list((probe_rep.get("tasks") or {}).get(cfg.task, {}).get("runs") or [])
                if probe_runs and probe_runs[0].get("failure_panel_png"):
                    for r in last_diagnostics:
                        if r.get("seed") == probe_seed:
                            r["failure_panel_png"] = probe_runs[0]["failure_panel_png"]
                            break
                    else:
                        last_diagnostics[0]["failure_panel_png"] = probe_runs[0]["failure_panel_png"]
            consecutive_failures = 1
            start_round = 1

    total_rounds = 1 + cfg.max_repairs + cfg.max_premise_escalations
    speed_rounds_used = 0

    round_idx = start_round
    while round_idx < total_rounds or speed_round_pending:
        is_speed_round = speed_round_pending
        speed_round_pending = False
        is_initial = (round_idx == 0) and not is_speed_round
        is_escalation = (round_idx > cfg.max_repairs) and not is_speed_round
        attempt_id = f"{cfg.task}_speed{speed_rounds_used + 1}" if is_speed_round else f"{cfg.task}_r{round_idx}"
        attempts_in_order.append(attempt_id)
        if is_speed_round:
            speed_rounds_used += 1

        visual_report = ""
        failure_analysis_text = ""
        specialist_meta: dict[str, Any] = {}
        active_notes = exp_bank.active_notes(task=cfg.task, include_candidates=False, limit=6)

        if is_initial or current_code is None:
            prompt = build_oneshot_prompt(
                cfg.task,
                physics_hint=cfg.physics_hint,
                experience_notes=active_notes or None,
            )
            stage_label = "oneshot"
        else:
            failure_tags = _collect_failure_tags(cfg.task, last_diagnostics)
            traj_summaries = [extract_trajectory_summary(d) for d in last_diagnostics[:3]]

            # Specialist 1: Multimodal Micrograph Analyst (Gemini 4 Neon / vision fallback)
            if not is_speed_round and round_idx == start_round and cfg.seed_visual_report_path and Path(cfg.seed_visual_report_path).exists():
                visual_report = Path(cfg.seed_visual_report_path).read_text(encoding="utf-8").strip()
                if visual_report:
                    v_out = cfg.out_dir / f"{attempt_id}_visual_report.md"
                    v_out.write_text(visual_report + "\n", encoding="utf-8")
                    specialist_meta["image_analyst_model"] = "t3-antigravity:gemini-4-neon-high(precomputed)"
                    specialist_meta["visual_report_path"] = str(v_out)
            elif not is_speed_round and image_analyst is not None:
                png_paths = [
                    Path(str(d["failure_panel_png"]))
                    for d in last_diagnostics
                    if d.get("failure_panel_png") and Path(str(d["failure_panel_png"])).exists()
                ][:2]
                if png_paths:
                    img_stats = ((last_diagnostics[0].get("trace_summary") or {}).get("images") or [])[:8]
                    v_prompt = build_image_analyst_prompt(cfg.task, failure_tags, img_stats)
                    try:
                        v_reply = image_analyst(v_prompt, png_paths)
                        total_specialist_calls += 1
                        total_input_tokens += int(v_reply.input_tokens)
                        total_output_tokens += int(v_reply.output_tokens)
                        visual_report = v_reply.text.strip()
                        v_out = cfg.out_dir / f"{attempt_id}_visual_report.md"
                        v_out.write_text(visual_report + "\n", encoding="utf-8")
                        specialist_meta["image_analyst_model"] = v_reply.model
                        specialist_meta["image_analyst_latency_s"] = v_reply.latency_s
                        specialist_meta["visual_report_path"] = str(v_out)
                        specialist_meta["failure_panels_inspected"] = [str(p) for p in png_paths]
                    except Exception as exc:
                        specialist_meta["image_analyst_error"] = repr(exc)

            # Specialist 2: Opposite-Family Failure Analyst & Experience-Note Extractor (Claude Fable 5.2)
            if not is_speed_round and failure_analyst is not None:
                f_prompt = build_failure_analyst_prompt(
                    task=cfg.task,
                    previous_code=current_code,
                    diagnostics=last_diagnostics,
                    trajectory_summaries=traj_summaries,
                    failure_tags=failure_tags,
                    visual_report=visual_report,
                )
                try:
                    f_reply = failure_analyst(f_prompt)
                    total_specialist_calls += 1
                    total_input_tokens += int(f_reply.input_tokens)
                    total_output_tokens += int(f_reply.output_tokens)
                    failure_analysis_text = f_reply.text.strip()
                    f_out = cfg.out_dir / f"{attempt_id}_failure_analysis.md"
                    f_out.write_text(failure_analysis_text + "\n", encoding="utf-8")
                    specialist_meta["failure_analyst_model"] = f_reply.model
                    specialist_meta["failure_analyst_latency_s"] = f_reply.latency_s
                    specialist_meta["failure_analysis_path"] = str(f_out)
                    parsed = _extract_json_dict(failure_analysis_text)
                    if parsed and parsed.get("experience_note"):
                        cand_rec = exp_bank.add_candidate(
                            task=cfg.task,
                            note=str(parsed["experience_note"]),
                            failure_tags=failure_tags,
                            source_attempt=attempt_id,
                            analyst_model=f_reply.model,
                        )
                        if cand_rec:
                            specialist_meta["candidate_experience_note_id"] = cand_rec["id"]
                            specialist_meta["candidate_experience_note"] = cand_rec["note"]
                except Exception as exc:
                    specialist_meta["failure_analyst_error"] = repr(exc)

            prompt = build_repair_prompt(
                task=cfg.task,
                previous_code=current_code,
                diagnostics=last_diagnostics,
                attempt_num=round_idx,
                premise_escalation=is_escalation,
                physics_hint=cfg.physics_hint,
                failure_tags=failure_tags,
                trajectory_summaries=traj_summaries,
                visual_report=visual_report,
                failure_analysis=failure_analysis_text,
                experience_notes=active_notes or None,
                speed_optimize=is_speed_round,
            )
            stage_label = (
                f"speed_polish_{speed_rounds_used}"
                if is_speed_round
                else ("premise_escalation" if is_escalation else f"repair_{round_idx}")
            )

        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        t_llm0 = time.perf_counter()
        try:
            reply = llm_fn(prompt)
        except Exception as exc:
            _append_log({
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "git_sha": git_sha,
                "attempt_id": attempt_id,
                "task": cfg.task,
                "stage": stage_label,
                "prompt_sha12": prompt_sha,
                "llm_error": repr(exc),
                "stage0_ok": False,
                "dev_score": None,
                "passed_all_dev": False,
                **specialist_meta,
            })
            raise
        llm_dt = reply.latency_s or (time.perf_counter() - t_llm0)

        total_llm_calls += 1
        total_input_tokens += int(reply.input_tokens)
        total_output_tokens += int(reply.output_tokens)

        code = extract_python_block(reply.text)
        code_path = cfg.out_dir / f"{attempt_id}.py"
        code_path.write_text(code, encoding="utf-8")
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]

        # Stage 0: Static AST compliance gate + exact task-metadata match (0 twin time)
        comp = check_skill_source(code, path=str(code_path), expected_task=cfg.task)
        if not comp.ok:
            consecutive_failures += 1
            if not is_speed_round:
                current_code = code
                last_diagnostics = [{
                    "seed": None,
                    "ok": False,
                    "seconds": 0.0,
                    "error": "Stage-0 compliance rejected: " + "; ".join(comp.violations),
                    "check_details": {"violations": comp.violations},
                    "failure_tags": ["stage0_compliance_violation"],
                }]
            _append_log({
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "git_sha": git_sha,
                "attempt_id": attempt_id,
                "task": cfg.task,
                "stage": stage_label,
                "model": reply.model,
                "prompt_sha12": prompt_sha,
                "code_sha12": code_sha,
                "llm_latency_s": round(llm_dt, 3),
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "stage0_ok": False,
                "violations": comp.violations,
                "twin_seconds": 0.0,
                "dev_score": None,
                "passed_all_dev": False,
                **specialist_meta,
            })
            if not is_speed_round:
                round_idx += 1
            continue

        attempt_frames_dir = (frames_root / attempt_id) if frames_root is not None else None

        # Stage 1: Fast smoke gate (parallel across smoke_seeds)
        smoke_kwargs: dict[str, Any] = {}
        if attempt_frames_dir is not None:
            smoke_kwargs["capture_frames_dir"] = attempt_frames_dir
        smoke_rep = evaluate_parallel(
            skills_path=code_path,
            seeds=cfg.smoke_seeds,
            tasks=[cfg.task],
            engine=cfg.engine,
            mode="isolated",
            workers=min(cfg.workers, len(cfg.smoke_seeds)),
            split_name="smoke_seeds",
            **smoke_kwargs,
        )
        total_twin_seconds += smoke_rep["total_wall_seconds"]
        smoke_task = smoke_rep["tasks"][cfg.task]
        smoke_tags = _collect_failure_tags(cfg.task, smoke_task["runs"])

        if not smoke_task["pass_all_seeds"]:
            consecutive_failures += 1
            if not is_speed_round:
                current_code = code
                last_diagnostics = smoke_task["runs"]
            score = smoke_task["score"]
            _append_log({
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "git_sha": git_sha,
                "attempt_id": attempt_id,
                "task": cfg.task,
                "stage": stage_label,
                "model": reply.model,
                "prompt_sha12": prompt_sha,
                "code_sha12": code_sha,
                "llm_latency_s": round(llm_dt, 3),
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "stage0_ok": True,
                "stage1_smoke_pass": False,
                "failure_tags": smoke_tags,
                "twin_seconds": smoke_rep["total_wall_seconds"],
                "smoke_score": score,
                "dev_score": None,
                "passed_all_dev": False,
                **specialist_meta,
            })
            if not is_speed_round:
                round_idx += 1
            continue

        # Stage 2: Full dev split (parallel across remaining dev_seeds, 6/6 particle coverage)
        extra_dev = [s for s in cfg.dev_seeds if s not in cfg.smoke_seeds]
        dev_rep = evaluate_parallel(
            skills_path=code_path,
            seeds=extra_dev if extra_dev else cfg.dev_seeds,
            tasks=[cfg.task],
            engine=cfg.engine,
            mode="isolated",
            workers=min(cfg.workers, len(extra_dev) if extra_dev else len(cfg.dev_seeds)),
            split_name="dev_seeds",
            **smoke_kwargs,
        )
        total_twin_seconds += dev_rep["total_wall_seconds"]

        combined_runs = list(smoke_task["runs"]) + (list(dev_rep["tasks"][cfg.task]["runs"]) if extra_dev else [])
        dev_tags = _collect_failure_tags(cfg.task, combined_runs)
        n_ok = sum(1 for r in combined_runs if r["ok"])
        dev_score, rate, mean_t, _official_mean_t = _official_task_score(combined_runs)
        passed_all = bool(combined_runs) and n_ok == len(combined_runs)

        pareto.record(
            attempt_id=attempt_id,
            task=cfg.task,
            code_path=code_path,
            code_sha12=code_sha,
            dev_pass_rate=rate,
            dev_mean_seconds=mean_t,
            dev_score=dev_score,
            passed_all_dev=passed_all,
            stage=stage_label,
        )

        if dev_score > 0.0 and dev_score > best_score:
            best_score = dev_score
            best_code = code
            best_attempt_id = attempt_id
            best_code_path = code_path
            best_mean_seconds = mean_t
            best_passed_all = passed_all

        _append_log({
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "attempt_id": attempt_id,
            "task": cfg.task,
            "stage": stage_label,
            "model": reply.model,
            "prompt_sha12": prompt_sha,
            "code_sha12": code_sha,
            "llm_latency_s": round(llm_dt, 3),
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "stage0_ok": True,
            "stage1_smoke_pass": True,
            "failure_tags": dev_tags,
            "twin_seconds": round(smoke_rep["total_wall_seconds"] + dev_rep["total_wall_seconds"], 3),
            "dev_pass_rate": round(rate, 4),
            "dev_mean_seconds": round(mean_t, 3),
            "dev_score": dev_score,
            "passed_all_dev": passed_all,
            **specialist_meta,
        })

        if passed_all:
            if (
                not is_speed_round
                and cfg.speed_target_seconds is not None
                and mean_t > cfg.speed_target_seconds
                and speed_rounds_used < cfg.max_speed_rounds
            ):
                current_code = code
                last_diagnostics = combined_runs
                speed_round_pending = True
                continue
            break

        if not is_speed_round:
            consecutive_failures += 1
            current_code = code
            last_diagnostics = [r for r in combined_runs if not r["ok"]]
            round_idx += 1

    # Optional unseen val_seeds check + PhysHow experience-note validation gate
    val_summary: dict[str, Any] | None = None
    validated_notes: list[dict[str, Any]] = []
    if cfg.validate_on_val and best_code_path is not None and cfg.val_seeds:
        val_rep = evaluate_parallel(
            skills_path=best_code_path,
            seeds=cfg.val_seeds,
            tasks=[cfg.task],
            engine=cfg.engine,
            mode="isolated",
            workers=min(cfg.workers, len(cfg.val_seeds)),
            split_name="val_seeds",
            out_path=cfg.out_dir / f"{best_attempt_id}_val.json",
        )
        total_twin_seconds += float(val_rep["total_wall_seconds"])
        val_task = val_rep["tasks"][cfg.task]
        val_summary = {
            "attempt_id": best_attempt_id,
            "val_score": val_task["score"],
            "val_pass_rate": val_task["success_rate"],
            "val_mean_seconds": val_task["mean_seconds"],
            "val_pass_all": val_task["pass_all_seeds"],
            "val_receipt": str(cfg.out_dir / f"{best_attempt_id}_val.json"),
        }
        # Update Pareto record with unseen val metrics
        for c in pareto.candidates:
            if c.attempt_id == best_attempt_id:
                c.val_score = val_task["score"]
                c.val_pass_rate = val_task["success_rate"]
                pareto.save()
                break
        # Gate PhysHow candidate experience notes only for attempts in the winning lineage
        val_ref = baseline_val_score if baseline_val_score is not None else 0.0
        allowed_lineage: set[str] | None = None
        if best_attempt_id in attempts_in_order:
            allowed_lineage = set(attempts_in_order[: attempts_in_order.index(best_attempt_id) + 1])
        validated_notes = exp_bank.gate_candidates_on_val(
            task=cfg.task,
            val_before=val_ref,
            val_after=float(val_task["score"]),
            winning_attempt=best_attempt_id,
            allowed_source_attempts=allowed_lineage,
        )
        _append_log({
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "attempt_id": best_attempt_id,
            "task": cfg.task,
            "stage": "val_gate",
            "twin_seconds": val_rep["total_wall_seconds"],
            "val_score": val_task["score"],
            "val_pass_rate": val_task["success_rate"],
            "val_mean_seconds": val_task["mean_seconds"],
            "val_pass_all": val_task["pass_all_seeds"],
            "experience_notes_gated": [
                {"id": n["id"], "status": n["status"], "val_delta": n["val_delta"]}
                for n in validated_notes
            ],
        })

    promoted_path: str | None = None
    if best_code is not None and best_score > 0.0 and cfg.promote_dir is not None:
        cfg.promote_dir.mkdir(parents=True, exist_ok=True)
        dest = cfg.promote_dir / f"{cfg.task}.py"
        meta_path = cfg.promote_dir / f".{cfg.task}.promotion.json"
        incumbent_score = -1.0
        if dest.exists() and meta_path.exists():
            try:
                incumbent_score = float(json.loads(meta_path.read_text(encoding="utf-8")).get("dev_score", -1.0))
            except Exception:
                incumbent_score = -1.0
        if best_score > incumbent_score:
            dest.write_text(best_code, encoding="utf-8")
            meta_path.write_text(
                json.dumps(
                    {
                        "task": cfg.task,
                        "dev_score": best_score,
                        "dev_mean_seconds": round(best_mean_seconds, 3),
                        "passed_all_dev": best_passed_all,
                        "val_summary": val_summary,
                        "attempt_id": best_attempt_id,
                        "git_sha": git_sha,
                        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            promoted_path = str(dest)

    return {
        "task": cfg.task,
        "git_sha": git_sha,
        "best_attempt_id": best_attempt_id,
        "best_dev_score": best_score if best_score >= 0.0 else None,
        "val_summary": val_summary,
        "promoted_path": promoted_path,
        "total_llm_calls": total_llm_calls,
        "total_specialist_calls": total_specialist_calls,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_twin_seconds": round(total_twin_seconds, 3),
        "log_path": str(log_path),
        "pareto_path": str(pareto.path),
        "experience_bank_path": str(exp_bank.path),
    }
