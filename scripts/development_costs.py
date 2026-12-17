"""Recompute Challenge 3.13 development accounting from primary recorded receipts.

Reads saved baseline, factory loop, diagnostic, speed-opt, sequential, and
historical official (`bf684ac`) receipts on disk, separates metered loop work
from unmetered standalone/speed-opt/carryover/grader interventions, writes
portable CSV tables under `docs/development/` plus `docs/per_task_development_logs.md`,
and verifies every figure against its source receipt.

Usage:
    .venv/bin/python scripts/development_costs.py --write
    .venv/bin/python scripts/development_costs.py --check
    .venv/bin/python scripts/development_costs.py --json
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
TASKS = (
    "tem_autofocus",
    "eucentric_height",
    "center_c2_aperture",
    "find_particles",
    "raster_count",
)
HISTORICAL_COMMIT = "bf684ac"
PERSONAL_PATH_RE = re.compile(r"(/home/(?!agent\b)[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+)")


def _read_json(rel: str) -> Any:
    p = REPO / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing required receipt: {rel}")
    return json.loads(p.read_text(encoding="utf-8"))


def _read_jsonl(rel: str) -> list[dict[str, Any]]:
    p = REPO / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing required log: {rel}")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_text(rel: str) -> str:
    p = REPO / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing required file: {rel}")
    return p.read_text(encoding="utf-8")


def _extract_root_cause(rel: str) -> str:
    p = REPO / rel
    if not p.exists():
        return ""
    txt = p.read_text(encoding="utf-8")
    m = re.search(r'"root_cause"\s*:\s*"((?:[^"\\]|\\.)*)"', txt)
    if m:
        try:
            return json.loads(f'"{m.group(1)}"')
        except json.JSONDecodeError:
            return m.group(1)
    for line in txt.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _diff_line_counts(old_text: str, new_text: str) -> tuple[int, int]:
    ins, dels = 0, 0
    for line in difflib.unified_diff(old_text.splitlines(), new_text.splitlines(), lineterm=""):
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            ins += 1
        elif line.startswith("-"):
            dels += 1
    return ins, dels


def _eval_task_stats(rel: str, task: str) -> dict[str, Any]:
    doc = _read_json(rel)
    if "tasks" in doc:
        td = doc["tasks"][task]
        runs = td.get("runs") or []
        n_ok = sum(1 for r in runs if r.get("ok"))
        sum_s = sum(float(r.get("seconds") or 0.0) for r in runs)
        return {
            "receipt": rel,
            "engine": doc.get("engine"),
            "mode": doc.get("mode"),
            "split": doc.get("split"),
            "seeds": doc.get("seeds"),
            "passed": n_ok,
            "total": len(runs),
            "pass_rate": td.get("success_rate"),
            "score": td.get("score"),
            "mean_s": td.get("mean_seconds"),
            "sum_s": round(sum_s, 3),
            "wall_s": doc.get("total_wall_seconds"),
        }
    # Observable-frame find_particles format
    runs = doc.get("runs") or []
    sum_s = sum(float(r.get("seconds") or 0.0) for r in runs)
    n_obs_ok = sum(1 for r in runs if r.get("observable_ok", r.get("obs_ok")))
    if n_obs_ok == 0 and doc.get("observable_frame_pass_rate") is not None and runs:
        n_obs_ok = round(float(doc["observable_frame_pass_rate"]) * len(runs))
    return {
        "receipt": rel,
        "engine": doc.get("engine"),
        "mode": "observable_frame_eval",
        "split": None,
        "seeds": doc.get("seeds"),
        "passed": n_obs_ok,
        "total": len(runs),
        "pass_rate": doc.get("observable_frame_pass_rate"),
        "score": doc.get("observable_frame_score"),
        "official_score": doc.get("official_score"),
        "mean_f1": doc.get("observable_frame_mean_f1"),
        "mean_s": doc.get("mean_seconds"),
        "sum_s": round(sum_s, 3),
        "wall_s": doc.get("total_wall_seconds"),
    }


def _inspect_factory_run(
    run_id: str,
    task: str,
    run_class: str,
    engine: str,
    run_label: str,
) -> dict[str, Any]:
    summary_rel = f"results/factory/{run_id}/swarm_summary.json"
    log_rel = f"results/factory/{run_id}/{task}/factory_log.jsonl"
    summaries = _read_json(summary_rel)
    summary = next(e for e in summaries if e["task"] == task)
    rows = _read_jsonl(log_rel)

    coder_calls = 0
    coder_in = 0
    coder_out = 0
    coder_lat_s = 0.0
    dev_rows_twin_s = 0.0
    val_gate_twin_s = 0.0
    working_vision_calls = 0
    failed_empty_vision_calls = 0
    errored_vision_calls = 0
    precomputed_vision_calls = 0
    unrecorded_vision_token_calls = 0
    analyst_calls = 0
    failed_iters = 0
    passed_iters = 0
    iterations: list[dict[str, Any]] = []

    for row in rows:
        stage = str(row.get("stage") or "")
        if stage == "seed_baseline":
            continue

        twin_s = float(row.get("twin_seconds") or 0.0)
        if stage == "val_gate":
            val_gate_twin_s += twin_s
            iterations.append(
                {
                    "run_class": run_class,
                    "task": task,
                    "run_id": run_id,
                    "run_label": run_label,
                    "engine": engine,
                    "attempt_id": row.get("attempt_id"),
                    "stage": stage,
                    "coder_model": "",
                    "coder_calls": 0,
                    "coder_in_tokens": 0,
                    "coder_out_tokens": 0,
                    "coder_latency_s": "",
                    "vision_model": "",
                    "vision_status": "none",
                    "analyst_model": "",
                    "twin_seconds": round(twin_s, 3),
                    "twin_metric": "parallel_wall",
                    "smoke_pass": "",
                    "dev_pass_rate": "",
                    "dev_score": "",
                    "val_pass_rate": row.get("val_pass_rate"),
                    "val_score": row.get("val_score"),
                    "failure_tags": "",
                    "receipt_path": log_rel,
                }
            )
            continue

        dev_rows_twin_s += twin_s
        if row.get("model"):
            coder_calls += 1
        c_in = int(row.get("input_tokens") or 0)
        c_out = int(row.get("output_tokens") or 0)
        c_lat = float(row.get("llm_latency_s") or 0.0)
        coder_in += c_in
        coder_out += c_out
        coder_lat_s += c_lat

        # Classify vision specialist status from actual saved report file
        v_model = str(row.get("image_analyst_model") or "")
        v_err = row.get("image_analyst_error")
        v_path = row.get("visual_report_path")
        if v_err:
            v_status = "error"
            errored_vision_calls += 1
        elif v_model:
            v_text = _read_text(v_path).strip() if v_path and (REPO / v_path).exists() else ""
            if "(precomputed)" in v_model:
                v_status = "precomputed_tokens_unrecorded"
                precomputed_vision_calls += 1
                unrecorded_vision_token_calls += 1
            elif not v_text:
                v_status = "failed_empty_report"
                failed_empty_vision_calls += 1
            else:
                v_status = "ok_tokens_unrecorded" if v_model.startswith("t3-antigravity:") else "ok"
                working_vision_calls += 1
                if v_model.startswith("t3-antigravity:"):
                    unrecorded_vision_token_calls += 1
        else:
            v_status = "none"

        a_model = str(row.get("failure_analyst_model") or "")
        if a_model:
            analyst_calls += 1

        smoke_pass = row.get("stage1_smoke_pass")
        passed_all_dev = bool(row.get("passed_all_dev"))
        if smoke_pass is False:
            failed_iters += 1
        elif smoke_pass is True:
            if passed_all_dev:
                passed_iters += 1
            else:
                # Passed smoke, partial dev pass (e.g., eucentric_height r2 = 5/6 dev)
                passed_iters += 1

        iterations.append(
            {
                "run_class": run_class,
                "task": task,
                "run_id": run_id,
                "run_label": run_label,
                "engine": engine,
                "attempt_id": row.get("attempt_id"),
                "stage": stage,
                "coder_model": str(row.get("model") or ""),
                "coder_calls": 1 if row.get("model") else 0,
                "coder_in_tokens": c_in,
                "coder_out_tokens": c_out,
                "coder_latency_s": round(c_lat, 3),
                "vision_model": v_model,
                "vision_status": v_status,
                "analyst_model": a_model,
                "twin_seconds": round(twin_s, 3),
                "twin_metric": "parallel_wall",
                "smoke_pass": smoke_pass,
                "dev_pass_rate": row.get("dev_pass_rate") if row.get("dev_pass_rate") is not None else "",
                "dev_score": row.get("dev_score") if row.get("dev_score") is not None else "",
                "val_pass_rate": "",
                "val_score": "",
                "failure_tags": "; ".join(row.get("failure_tags") or []),
                "receipt_path": log_rel,
            }
        )

    tot_in = int(summary.get("total_input_tokens") or 0)
    tot_out = int(summary.get("total_output_tokens") or 0)
    tot_twin = float(summary.get("total_twin_seconds") or 0.0)
    spec_in = tot_in - coder_in
    spec_out = tot_out - coder_out
    probe_twin_s = round(tot_twin - dev_rows_twin_s - val_gate_twin_s, 3)

    # Invariant checks directly against factory.py semantics
    assert coder_calls == int(summary.get("total_llm_calls") or 0), (
        f"{run_id}/{task}: coder_calls {coder_calls} != summary {summary.get('total_llm_calls')}"
    )
    assert spec_in >= 0 and spec_out >= 0, f"{run_id}/{task}: negative specialist token diff"
    assert probe_twin_s >= -0.01, f"{run_id}/{task}: negative probe_twin_s={probe_twin_s}"
    probe_twin_s = max(0.0, probe_twin_s)

    logged_spec_calls = int(summary.get("total_specialist_calls") or 0)
    assert logged_spec_calls == (working_vision_calls + failed_empty_vision_calls + analyst_calls), (
        f"{run_id}/{task}: specialist call count mismatch ({logged_spec_calls} vs "
        f"{working_vision_calls}+{failed_empty_vision_calls}+{analyst_calls})"
    )

    return {
        "run_id": run_id,
        "run_label": run_label,
        "run_class": run_class,
        "task": task,
        "engine": engine,
        "summary_path": summary_rel,
        "log_path": log_rel,
        "best_attempt_id": summary.get("best_attempt_id"),
        "best_dev_score": summary.get("best_dev_score"),
        "val_summary": summary.get("val_summary"),
        "coder_calls": coder_calls,
        "logged_specialist_calls": logged_spec_calls,
        "working_vision_calls": working_vision_calls,
        "failed_empty_vision_calls": failed_empty_vision_calls,
        "errored_vision_calls": errored_vision_calls,
        "precomputed_vision_calls": precomputed_vision_calls,
        "unrecorded_vision_token_calls": unrecorded_vision_token_calls,
        "analyst_calls": analyst_calls,
        "coder_in_tokens": coder_in,
        "coder_out_tokens": coder_out,
        "specialist_in_tokens": spec_in,
        "specialist_out_tokens": spec_out,
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "coder_latency_s": round(coder_lat_s, 3),
        "probe_twin_s": probe_twin_s,
        "dev_rows_twin_s": round(dev_rows_twin_s, 3),
        "val_gate_twin_s": round(val_gate_twin_s, 3),
        "total_twin_s": round(tot_twin, 3),
        "failed_smoke_iters": failed_iters,
        "passed_smoke_iters": passed_iters,
        "iterations": iterations,
    }


def collect_accounting() -> dict[str, Any]:
    gen_list = _read_json("results/baselines/oneshot_codex_gpt63astra_dev6/generation.json")
    gen_by_task = {g["task"]: g for g in gen_list}
    base_eval = _read_json("results/baselines/oneshot_codex_gpt63astra_dev6/eval.json")

    primary_run_specs: dict[str, list[tuple[str, str, str]]] = {
        "tem_autofocus": [
            ("af_speed_wp4_20261215T222544Z", "chrome", "WP4 speed polish (Chloe)"),
        ],
        "eucentric_height": [
            ("factory_v2_eucentric_3role", "python", "3-role repair (Gabe)"),
        ],
        "center_c2_aperture": [
            ("factory_v2_c2_3role", "python", "3-role repair + C2 guidance (Joint)"),
        ],
        "find_particles": [
            ("cold_particles_frozen_v1", "python", "Cold run on frozen factory"),
            ("find_particles_followup_v2", "python", "Follow-up repair (seeded from cold r3)"),
        ],
        "raster_count": [
            ("cold_particles_frozen_v1", "python", "Cold run on frozen factory"),
        ],
    }

    ablation_run_specs = [
        ("ablation_eucentric_real_neon_r1", "eucentric_height", "python", "Vision ablation r1 (T3 bridge error)"),
        ("ablation_eucentric_real_neon_v2", "eucentric_height", "python", "Vision ablation r1 (precomputed Neon)"),
    ]

    # Separate Chrome verification receipts for factory-produced skills (pre-speedopt)
    chrome_verify_specs: dict[str, dict[str, str | None]] = {
        "tem_autofocus": {
            "dev": None,  # WP4 already ran on Chrome dev
            "val": "results/factory/wp5_val_chrome_20261215/val_speed2_chrome.json",
            "val_control": "results/factory/wp5_val_chrome_20261215/val_baseline_chrome.json",
        },
        "eucentric_height": {
            "dev": "results/factory/factory_v2_eucentric_3role/chrome_verify/chrome_dev_seeds.json",
            "val": "results/factory/factory_v2_eucentric_3role/chrome_verify/chrome_val_seeds.json",
        },
        "center_c2_aperture": {
            "dev": "results/factory/factory_v2_c2_3role/chrome_verify/chrome_dev_seeds.json",
            "val": "results/factory/factory_v2_c2_3role/chrome_verify/chrome_val_seeds.json",
        },
        "find_particles": {
            "dev": None,
            "val": None,
        },
        "raster_count": {
            "dev": "results/factory/cold_particles_frozen_v1/chrome_verify/chrome_raster_count_dev_seeds.json",
            "val": "results/factory/cold_particles_frozen_v1/chrome_verify/chrome_raster_count_val_seeds.json",
            "val_carryover": "results/factory/cold_particles_frozen_v1/chrome_verify/chrome_raster_count_val_seeds_carryover_safe.json",
        },
    }

    # Historical bf684ac speed_opt receipts per task
    speed_opt_receipts: dict[str, list[str]] = {
        "tem_autofocus": [
            "results/speed_opt/tem_autofocus/dev6_chrome.json",
            "results/speed_opt/tem_autofocus/dev6_chrome_seq.json",
            "results/speed_opt/tem_autofocus/val6_chrome.json",
        ],
        "eucentric_height": [
            "results/speed_opt/eucentric_height/baseline_smoke_chrome.json",
            "results/speed_opt/eucentric_height/dev6_chrome.json",
            "results/speed_opt/eucentric_height/dev6_seq_chrome.json",
            "results/speed_opt/eucentric_height/val6_chrome.json",
        ],
        "center_c2_aperture": [
            "results/speed_opt/center_c2_aperture/baseline_smoke_chrome.json",
            "results/speed_opt/center_c2_aperture/dev6_chrome.json",
            "results/speed_opt/center_c2_aperture/val6_chrome.json",
        ],
        "find_particles": [
            "results/speed_opt/find_particles/dev6_chrome.json",
            "results/speed_opt/find_particles/val6_chrome.json",
        ],
        "raster_count": [
            "results/speed_opt/raster_count/dev6_chrome.json",
            "results/speed_opt/raster_count/val6_chrome.json",
        ],
    }

    # Preserve the historical diff even after later transfer experiments.
    previous = _read_json("results/checked_2286959/area_baseline_val6.json")
    post_speedopt_diffs = {}
    for task in TASKS:
        candidate = _read_text(f"results/speed_opt/{task}/candidate.py")
        path = {
            "raster_count": "results/checked_2286959/area_baseline.py",
            "find_particles": "results/particle_study/baseline/skills/find_particles.py",
        }.get(task, f"skills/{task}.py")
        source = (REPO / path).read_bytes()
        if hashlib.sha256(source).hexdigest() != previous["sha256"][task]:
            raise ValueError(f"Historical skill hash mismatch for {task}")
        historical = source.decode()
        ins, dels = _diff_line_counts(candidate, historical)
        post_speedopt_diffs[task] = {
            "source": path,
            "identical": candidate == historical,
            "insertions": ins,
            "deletions": dels,
        }

    # The baseline launcher replaced the failed requests on retry. Only the
    # contemporaneous decision log retained their tasks and timeout.
    baseline_note = next(line for line in _read_text("decisions.tsv").splitlines() if "\tbaseline-001\t" in line)
    timeout_tasks = ("find_particles", "raster_count")
    if "/".join(timeout_tasks) + " timed out at 300s" not in baseline_note:
        raise ValueError("Review baseline-001 timeout accounting")
    all_iterations: list[dict[str, Any]] = []
    task_summaries: list[dict[str, Any]] = []
    primary_runs_by_task: dict[str, list[dict[str, Any]]] = {}

    for task in TASKS:
        g = gen_by_task[task]
        b_stats = _eval_task_stats("results/baselines/oneshot_codex_gpt63astra_dev6/eval.json", task)
        b_runs = base_eval["tasks"][task]["runs"]
        b_tags = []
        # Baseline failure tags from first factory seed_baseline record
        first_run_id = primary_run_specs[task][0][0]
        first_log = _read_jsonl(f"results/factory/{first_run_id}/{task}/factory_log.jsonl")
        if first_log and first_log[0].get("stage") == "seed_baseline":
            b_tags = list(first_log[0].get("failure_tags") or [])

        if task in timeout_tasks:
            all_iterations.append({
                "run_class": "baseline_timeout",
                "task": task,
                "run_id": "baseline-001",
                "run_label": "First request, reconstructed from the decision log",
                "attempt_id": f"{task}_timeout",
                "stage": "generation",
                "engine": "—",
                "vision_status": "none",
                "analyst_model": "",
                "coder_model": g["model"],
                "coder_calls": 1,
                "twin_seconds": 0,
                "twin_metric": "no draft evaluated",
                "failure_tags": "timeout_300s_tokens_unknown",
                "receipt_path": "decisions.tsv",
            })
        all_iterations.append(
            {
                "run_class": "baseline",
                "task": task,
                "run_id": "oneshot_codex_gpt63astra_dev6",
                "run_label": "1-shot baseline (Gabe)",
                "engine": "chrome",
                "attempt_id": f"{task}_baseline",
                "stage": "oneshot",
                "coder_model": g["model"],
                "coder_calls": int(g["llm_calls"]),
                "coder_in_tokens": int(g["input_tokens"]),
                "coder_out_tokens": int(g["output_tokens"]),
                "coder_latency_s": round(float(g["latency_s"]), 3),
                "vision_model": "",
                "vision_status": "none",
                "analyst_model": "",
                "twin_seconds": b_stats["sum_s"],
                "twin_metric": "sum_6_seeds_in_shared_10w_pool",
                "smoke_pass": all(bool(r["ok"]) for r in b_runs if r["seed"] in (1, 2)),
                "dev_pass_rate": round(float(b_stats["pass_rate"]), 4),
                "dev_score": b_stats["score"],
                "val_pass_rate": "",
                "val_score": "",
                "failure_tags": "; ".join(b_tags),
                "receipt_path": "results/baselines/oneshot_codex_gpt63astra_dev6/eval.json",
            }
        )

        runs = [
            _inspect_factory_run(rid, task, "primary_loop", eng, lbl)
            for rid, eng, lbl in primary_run_specs[task]
        ]
        primary_runs_by_task[task] = runs
        for r in runs:
            all_iterations.extend(r["iterations"])

        loop_coder_calls = sum(r["coder_calls"] for r in runs)
        loop_spec_calls = sum(r["logged_specialist_calls"] for r in runs)
        loop_working_vis = sum(r["working_vision_calls"] for r in runs)
        loop_empty_vis = sum(r["failed_empty_vision_calls"] for r in runs)
        loop_precomp_vis = sum(r["precomputed_vision_calls"] for r in runs)
        loop_unrec_vis_tok = sum(r["unrecorded_vision_token_calls"] for r in runs)
        loop_analyst_calls = sum(r["analyst_calls"] for r in runs)
        loop_coder_in = sum(r["coder_in_tokens"] for r in runs)
        loop_coder_out = sum(r["coder_out_tokens"] for r in runs)
        loop_spec_in = sum(r["specialist_in_tokens"] for r in runs)
        loop_spec_out = sum(r["specialist_out_tokens"] for r in runs)
        loop_probe_s = round(sum(r["probe_twin_s"] for r in runs), 3)
        loop_dev_s = round(sum(r["dev_rows_twin_s"] for r in runs), 3)
        loop_val_s = round(sum(r["val_gate_twin_s"] for r in runs), 3)
        loop_tot_s = round(sum(r["total_twin_s"] for r in runs), 3)
        loop_failed_smoke = sum(r["failed_smoke_iters"] for r in runs)

        cv_spec = chrome_verify_specs[task]
        cv_dev = _eval_task_stats(cv_spec["dev"], task) if cv_spec.get("dev") else None
        cv_val = _eval_task_stats(cv_spec["val"], task) if cv_spec.get("val") else None
        cv_val_ctrl = _eval_task_stats(cv_spec["val_control"], task) if cv_spec.get("val_control") else None
        cv_val_co = _eval_task_stats(cv_spec["val_carryover"], task) if cv_spec.get("val_carryover") else None

        hist_0a7_dev = _eval_task_stats("results/official_0a7f657/isolated_dev6_chrome.json", task)
        hist_0a7_val = _eval_task_stats("results/official_0a7f657/isolated_val6_chrome.json", task)
        hist_0a7_seq3 = _eval_task_stats("results/official_0a7f657/sequential_val3_chrome.json", task)
        hist_0a7_seq6 = _eval_task_stats("results/official_0a7f657/sequential_val6_chrome.json", task)
        hist_d68_dev = _eval_task_stats("results/official_d6834ac/isolated_dev6_chrome.json", task)
        hist_d68_val = _eval_task_stats("results/official_d6834ac/isolated_val6_chrome.json", task)

        # Speed-opt recorded receipt twin time (chrome receipts only; exploratory runs unmetered)
        so_wall_s = 0.0
        so_sum_s = 0.0
        so_missing_wall = False
        for rel in speed_opt_receipts[task]:
            st = _eval_task_stats(rel, task)
            so_sum_s += st["sum_s"]
            if st["wall_s"] is None:
                so_missing_wall = True
            else:
                so_wall_s += float(st["wall_s"])
        if task == "raster_count":
            co_list = _read_json("results/speed_opt/raster_count/carryover_chrome.json")
            so_sum_s += sum(float(x["c2"]["seconds"]) + float(x["raster_count"]["seconds"]) for x in co_list)
            so_missing_wall = True

        loop_solved = task != "find_particles"
        task_summaries.append(
            {
                "task": task,
                "loop_engine": primary_run_specs[task][0][1],
                "baseline_calls": 1,
                "extra_baseline_timeouts": int(task in timeout_tasks),
                "baseline_in_tokens": int(g["input_tokens"]),
                "baseline_out_tokens": int(g["output_tokens"]),
                "baseline_exec_sum_s": b_stats["sum_s"],
                "baseline_dev_passed": b_stats["passed"],
                "baseline_dev_total": b_stats["total"],
                "baseline_dev_score": b_stats["score"],
                "loop_runs": len(runs),
                "loop_iterations": loop_coder_calls,
                "loop_failed_smoke_iters": loop_failed_smoke,
                "loop_coder_calls": loop_coder_calls,
                "loop_logged_specialist_calls": loop_spec_calls,
                "loop_working_vision_calls": loop_working_vis,
                "loop_failed_empty_vision_calls": loop_empty_vis,
                "loop_precomputed_vision_calls": loop_precomp_vis,
                "loop_analyst_calls": loop_analyst_calls,
                "unrecorded_vision_token_calls": loop_unrec_vis_tok,
                "loop_coder_in_tokens": loop_coder_in,
                "loop_coder_out_tokens": loop_coder_out,
                "loop_specialist_in_tokens": loop_spec_in,
                "loop_specialist_out_tokens": loop_spec_out,
                "metered_total_in_tokens": int(g["input_tokens"]) + loop_coder_in + loop_spec_in,
                "metered_total_out_tokens": int(g["output_tokens"]) + loop_coder_out + loop_spec_out,
                "loop_probe_wall_s": loop_probe_s,
                "loop_dev_wall_s": loop_dev_s,
                "loop_val_gate_wall_s": loop_val_s,
                "loop_total_wall_s": loop_tot_s,
                "loop_solved": loop_solved,
                "chrome_verify_dev": cv_dev,
                "chrome_verify_val": cv_val,
                "chrome_verify_val_control": cv_val_ctrl,
                "chrome_verify_val_carryover": cv_val_co,
                "speed_opt_recorded_sum_s": round(so_sum_s, 3),
                "speed_opt_recorded_wall_s": None if so_missing_wall else round(so_wall_s, 3),
                "post_speedopt_diff_bf684ac": post_speedopt_diffs[task],
                "hist_d6834ac_dev": hist_d68_dev,
                "hist_d6834ac_val": hist_d68_val,
                "hist_0a7f657_dev": hist_0a7_dev,
                "hist_0a7f657_val": hist_0a7_val,
                "hist_0a7f657_seq3": hist_0a7_seq3,
                "hist_0a7f657_seq6": hist_0a7_seq6,
            }
        )

    ablation_runs = [
        _inspect_factory_run(rid, task, "diagnostic_ablation", eng, lbl)
        for rid, task, eng, lbl in ablation_run_specs
    ]
    for r in ablation_runs:
        all_iterations.extend(r["iterations"])

    # Standalone diagnostic / post-loop receipt summaries
    c2_sweep = _read_json("results/diagnostics/c2_observable_sweep_20261215T220434Z/correlation_summary.json")
    fp_seed_r3 = _read_json("results/factory/find_particles_followup_v2/seed_r3/eval.json")
    af_carryover = _read_json("results/factory/af_speed_wp4_20261215T222544Z/carryover_compare/carryover_comparison.json")
    fp_obs_dev_ch = _eval_task_stats("results/diagnostics/find_particles_observable_dev6_chrome.json", "find_particles")
    fp_obs_val_ch = _eval_task_stats("results/diagnostics/find_particles_observable_val6_chrome.json", "find_particles")
    fp_obs_dev_py = _eval_task_stats("results/diagnostics/find_particles_observable_dev6_py.json", "find_particles")
    fp_obs_val_py = _eval_task_stats("results/diagnostics/find_particles_observable_val6_py.json", "find_particles")
    oracle_ceil = _read_json("results/diagnostics/find_particles_oracle_ceiling.json")

    seq_before = _read_json("results/sequential/chrome_4skill_val3_sequential.json")
    seq_after = _read_json("results/sequential/chrome_4skill_val3_sequential_final.json")
    seq_so_val3 = _read_json("results/sequential/chrome_4skill_val3_sequential_speedopt.json")
    seq_so_val6 = _read_json("results/sequential/chrome_4skill_val6_sequential_speedopt.json")
    off_d68_dev = _read_json("results/official_d6834ac/isolated_dev6_chrome.json")
    off_d68_val = _read_json("results/official_d6834ac/isolated_val6_chrome.json")
    off_d68_seq3 = _read_json("results/official_d6834ac/sequential_val3_chrome.json")
    off_d68_seq6 = _read_json("results/official_d6834ac/sequential_val6_chrome.json")
    off_0a7_dev = _read_json("results/official_0a7f657/isolated_dev6_chrome.json")
    off_0a7_val = _read_json("results/official_0a7f657/isolated_val6_chrome.json")
    off_0a7_seq3 = _read_json("results/official_0a7f657/sequential_val3_chrome.json")
    off_0a7_seq6 = _read_json("results/official_0a7f657/sequential_val6_chrome.json")

    # Build phase accounting rows
    base_in_tot = sum(t["baseline_in_tokens"] for t in task_summaries)
    base_out_tot = sum(t["baseline_out_tokens"] for t in task_summaries)
    loop_coder_calls_tot = sum(t["loop_coder_calls"] for t in task_summaries)
    loop_spec_calls_tot = sum(t["loop_logged_specialist_calls"] for t in task_summaries)
    loop_precomp_vis_tot = sum(t["loop_precomputed_vision_calls"] for t in task_summaries)
    loop_empty_vis_tot = sum(t["loop_failed_empty_vision_calls"] for t in task_summaries)
    loop_in_tot = sum(t["loop_coder_in_tokens"] + t["loop_specialist_in_tokens"] for t in task_summaries)
    loop_out_tot = sum(t["loop_coder_out_tokens"] + t["loop_specialist_out_tokens"] for t in task_summaries)
    loop_wall_tot = round(sum(t["loop_total_wall_s"] for t in task_summaries), 3)

    abl_in_tot = sum(r["total_in_tokens"] for r in ablation_runs)
    abl_out_tot = sum(r["total_out_tokens"] for r in ablation_runs)
    abl_wall_tot = round(sum(r["total_twin_s"] for r in ablation_runs), 3)

    # Speed-opt recorded receipt twin time (chrome receipts only; exploratory runs unmetered)
    speed_opt_wall_known_tot = 0.0
    speed_opt_sum_tot = 0.0
    for task in TASKS:
        for rel in speed_opt_receipts[task]:
            st = _eval_task_stats(rel, task)
            speed_opt_sum_tot += st["sum_s"]
            if st["wall_s"] is not None:
                speed_opt_wall_known_tot += float(st["wall_s"])
    rc_so_co = _read_json("results/speed_opt/raster_count/carryover_chrome.json")
    rc_so_co_sum = sum(float(x["c2"]["seconds"]) + float(x["raster_count"]["seconds"]) for x in rc_so_co)
    speed_opt_sum_tot = round(speed_opt_sum_tot + rc_so_co_sum, 3)

    def _sum_eval_runs(doc: dict[str, Any]) -> float:
        return round(
            sum(float(r.get("seconds") or 0.0) for td in (doc.get("tasks") or {}).values() for r in (td.get("runs") or [])),
            3,
        )

    seq_co_iso = _read_json(
        "results/factory/cold_particles_frozen_v1/chrome_verify/chrome_raster_count_val_seeds_carryover_safe.json"
    )
    seq_phase_wall = round(
        float(seq_before["total_wall_seconds"])
        + float(seq_after["total_wall_seconds"])
        + float(seq_co_iso["total_wall_seconds"]),
        3,
    )
    seq_phase_sum = round(_sum_eval_runs(seq_before) + _sum_eval_runs(seq_after) + _sum_eval_runs(seq_co_iso), 3)

    speed_opt_phase_wall = round(
        speed_opt_wall_known_tot
        + float(seq_so_val3["total_wall_seconds"])
        + float(seq_so_val6["total_wall_seconds"]),
        3,
    )
    speed_opt_phase_sum = round(speed_opt_sum_tot + _sum_eval_runs(seq_so_val3) + _sum_eval_runs(seq_so_val6), 3)

    d68_wall_tot = round(
        float(off_d68_dev["total_wall_seconds"])
        + float(off_d68_val["total_wall_seconds"])
        + float(off_d68_seq3["total_wall_seconds"])
        + float(off_d68_seq6["total_wall_seconds"]),
        3,
    )
    a07_wall_tot = round(
        float(off_0a7_dev["total_wall_seconds"])
        + float(off_0a7_val["total_wall_seconds"])
        + float(off_0a7_seq3["total_wall_seconds"])
        + float(off_0a7_seq6["total_wall_seconds"]),
        3,
    )
    grader_phase_sum = round(
        _sum_eval_runs(off_d68_dev)
        + _sum_eval_runs(off_d68_val)
        + _sum_eval_runs(off_d68_seq3)
        + _sum_eval_runs(off_d68_seq6)
        + _sum_eval_runs(off_0a7_dev)
        + _sum_eval_runs(off_0a7_val)
        + _sum_eval_runs(off_0a7_seq3)
        + _sum_eval_runs(off_0a7_seq6),
        3,
    )

    phases = [
        {
            "phase_id": "1_oneshot_baseline",
            "category": "metered_baseline",
            "tasks": "all_5",
            "models": "codex:gpt-6.3-astra:high",
            "llm_metering": "5 logged plus 2 timeouts with unknown tokens",
            "recorded_coder_calls": 5,
            "extra_baseline_timeouts": len(timeout_tasks),
            "recorded_specialist_calls": 0,
            "recorded_in_tokens": base_in_tot,
            "recorded_out_tokens": base_out_tot,
            "recorded_wall_seconds": round(float(base_eval["total_wall_seconds"]), 3),
            "recorded_trial_sum_seconds": round(float(base_eval["sum_trial_seconds"]), 3),
            "twin_seconds_kind": "shared 10-worker Chrome wall / sum of 30 trials",
            "validation_split_status": "dev_seeds only",
            "notes": "1/5 passed (tem_autofocus 6/6); 4/5 failed 0/6 on Chrome dev_seeds.",
            "evidence_paths": "decisions.tsv; results/baselines/oneshot_codex_gpt63astra_dev6/generation.json; results/baselines/oneshot_codex_gpt63astra_dev6/eval.json",
        },
        {
            "phase_id": "2_primary_factory_loops",
            "category": "metered_factory_loop",
            "tasks": "all_5 (4 solved, find_particles 0/6)",
            "models": "gpt-6.3-astra + gpt-6-luna (AF WP4) + opus-5-5 / fable-5-2 (analyst) + gemini-4-neon (vision)",
            "llm_metering": "partial_vision_tokens_unrecorded",
            "recorded_coder_calls": loop_coder_calls_tot,
            "recorded_specialist_calls": loop_spec_calls_tot,
            "recorded_in_tokens": loop_in_tot,
            "recorded_out_tokens": loop_out_tot,
            "recorded_wall_seconds": loop_wall_tot,
            "recorded_trial_sum_seconds": "",
            "twin_seconds_kind": "sum of twin wall times excluding model inference (AF=chrome 502.6s; EH/C2/FP/RC=python 1404.6s incl. probes+val_gate); per-seed sum unlogged",
            "validation_split_status": "initial val_gate on val_seeds (no per-seed tuning; EH/C2/RC)",
            "notes": (
                f"Includes {loop_empty_vis_tot} empty image reports on eucentric_height. Request count excludes "
                f"{loop_precomp_vis_tot} precomputed Neon report on C2 r1. All live/precomputed t3-antigravity "
                "Neon vision calls record 0/0 tokens. Separate Chrome verify receipts exist for AF/EH/C2/RC."
            ),
            "evidence_paths": "results/factory/*/swarm_summary.json; results/factory/*/*/factory_log.jsonl",
        },
        {
            "phase_id": "3_preloop_sweeps_and_ablations",
            "category": "metered_and_zero_llm_diagnostics",
            "tasks": "tem_autofocus; eucentric_height; center_c2_aperture; find_particles",
            "models": "gpt-6.3-astra + opus-5-5 + gemini-4-neon (EH ablations); zero-LLM sweeps",
            "llm_metering": "partial_vision_tokens_unrecorded",
            "recorded_coder_calls": sum(r["coder_calls"] for r in ablation_runs),
            "recorded_specialist_calls": sum(
                r["logged_specialist_calls"] for r in ablation_runs
            ),
            "recorded_in_tokens": abl_in_tot,
            "recorded_out_tokens": abl_out_tot,
            "recorded_wall_seconds": round(
                abl_wall_tot + float(c2_sweep["wall_seconds"]) + float(fp_seed_r3["total_wall_seconds"]), 3
            ),
            "recorded_trial_sum_seconds": round(
                sum(float(r["seconds"]) for r in af_carryover["baseline"]["runs"])
                + sum(float(r["seconds"]) for r in af_carryover["candidate"]["runs"]),
                3,
            ),
            "twin_seconds_kind": "wall=python (EH ablations 134.8s + C2 sweep 62.2s + FP seed_r3 5.0s); trial_sum=AF Chrome dirty-Z carryover compare (295.9s)",
            "validation_split_status": "smoke_seeds / dev_seeds only",
            "notes": (
                "One reused height report excluded. C2 sweep informed the aperture run. Branch origin/chloe-microscopy-skills "
                "also archives 2 earlier failed gpt-6-luna C2 loops (6 repairs, 0/2 smoke) and 1 0-LLM AF Chrome infra-fail."
            ),
            "evidence_paths": "results/factory/ablation_eucentric_real_neon_*; results/diagnostics/c2_observable_sweep_20261215T220434Z/correlation_summary.json",
        },
        {
            "phase_id": "4_upstream_grader_oracle_audit",
            "category": "outside_loop_diagnostic",
            "tasks": "find_particles",
            "models": "none (diagnostic script + upstream report)",
            "llm_metering": "unmetered_script_authoring",
            "recorded_coder_calls": "",
            "recorded_specialist_calls": "",
            "recorded_in_tokens": "",
            "recorded_out_tokens": "",
            "recorded_wall_seconds": "",
            "recorded_trial_sum_seconds": "",
            "twin_seconds_kind": "unrecorded in find_particles_oracle_ceiling.json",
            "validation_split_status": "dev_seeds only",
            "notes": "Perfect image-frame detections failed all six checks (mean F1=0.0083 cal ON, 0.0069 OFF) on MLM3_Challenges@7043f1d from 62.8-446.6 nm t=0 offset; upstream patched in d6834ac and 0a7f657.",
            "evidence_paths": "results/diagnostics/find_particles_oracle_ceiling.json; scripts/verify_find_particles_oracle_ceiling.py",
        },
        {
            "phase_id": "5_standalone_astra_find_particles",
            "category": "outside_loop_standalone_synthesis",
            "tasks": "find_particles",
            "models": "gpt-6.3-astra (outside factory.py)",
            "llm_metering": "unmetered",
            "recorded_coder_calls": "",
            "recorded_specialist_calls": "",
            "recorded_in_tokens": "",
            "recorded_out_tokens": "",
            "recorded_wall_seconds": "",
            "recorded_trial_sum_seconds": round(
                fp_obs_dev_ch["sum_s"] + fp_obs_val_ch["sum_s"] + fp_obs_dev_py["sum_s"] + fp_obs_val_py["sum_s"],
                3,
            ),
            "twin_seconds_kind": "verification receipts only (4 observable-frame JSONs omitted wall time; exploratory twin probes unmetered)",
            "validation_split_status": "initial observable-frame val_seeds check (6/6, 0.9179; old official 0/6)",
            "notes": "Synthesized standalone by Astra AFTER 6 factory loop failures (0/6). Not produced by autonomous factory loop.",
            "evidence_paths": "results/diagnostics/find_particles_observable_dev6_chrome.json; results/diagnostics/find_particles_observable_val6_chrome.json",
        },
        {
            "phase_id": "6_sequential_carryover_fix",
            "category": "outside_loop_carryover_fix",
            "tasks": "raster_count (verified with 4-skill sequence)",
            "models": "outside factory.py (unmetered session)",
            "llm_metering": "unmetered",
            "recorded_coder_calls": "",
            "recorded_specialist_calls": "",
            "recorded_in_tokens": "",
            "recorded_out_tokens": "",
            "recorded_wall_seconds": seq_phase_wall,
            "recorded_trial_sum_seconds": seq_phase_sum,
            "twin_seconds_kind": "verification receipts only (3 Chrome JSONs: 605.0s fail + 660.4s fix + 108.3s iso val; exploratory probes unmetered)",
            "validation_split_status": "REUSED val_seeds (51,53,54 used to diagnose 0/3 carryover fail and verify beam-shift recovery)",
            "notes": "Caught beamShift=0.54 carryover after center_c2_aperture; added beam-shift centroid recovery to skills/raster_count.py.",
            "evidence_paths": "results/sequential/chrome_4skill_val3_sequential.json; results/sequential/chrome_4skill_val3_sequential_final.json",
        },
        {
            "phase_id": "7_gemini_physics_speed_pass",
            "category": "outside_loop_speed_optimization",
            "tasks": "all_5 (5 parallel agents)",
            "models": "gemini-4-neon (high), outside factory.py",
            "llm_metering": "unmetered",
            "recorded_coder_calls": "",
            "recorded_specialist_calls": "",
            "recorded_in_tokens": "",
            "recorded_out_tokens": "",
            "recorded_wall_seconds": speed_opt_phase_wall,
            "recorded_trial_sum_seconds": speed_opt_phase_sum,
            "twin_seconds_kind": "verification receipts only (wall excludes speed_opt/find_particles & raster_count carryover which omitted wall; trial_sum covers all saved speed_opt + seq speedopt JSONs; exploratory calls unmetered)",
            "validation_split_status": "REUSED val_seeds (historical pre-patch check; holdouts sealed)",
            "notes": "Separate parallel speed-optimization sprint archived in results/speed_opt/; cut 5-task Chrome runtime ~8-11x while preserving pass rates.",
            "evidence_paths": "results/speed_opt/*/val6_chrome.json; results/sequential/chrome_4skill_val6_sequential_speedopt.json",
        },
        {
            "phase_id": "8_grader_and_carryover_adaptations_bf684ac",
            "category": "outside_loop_grader_adaptation",
            "tasks": "tem_autofocus; eucentric_height; find_particles; raster_count (C2 unchanged)",
            "models": "outside factory.py (unmetered patches)",
            "llm_metering": "unmetered",
            "recorded_coder_calls": "",
            "recorded_specialist_calls": "",
            "recorded_in_tokens": "",
            "recorded_out_tokens": "",
            "recorded_wall_seconds": round(d68_wall_tot + a07_wall_tot, 3),
            "recorded_trial_sum_seconds": grader_phase_sum,
            "twin_seconds_kind": f"verification receipts only (official_d6834ac 4 Chrome runs={d68_wall_tot:.1f}s wall + official_0a7f657 4 Chrome runs={a07_wall_tot:.1f}s wall)",
            "validation_split_status": "REUSED val_seeds (historical snapshot at bf684ac; holdouts remained sealed)",
            "notes": "Tilt restoration (AF/EH), zero-defocus anchor + flux adaptation (FP on d6834ac), and relative -3.0um/-5.5um focus guard (RC on 0a7f657).",
            "evidence_paths": "results/official_d6834ac/*.json; results/official_0a7f657/*.json; decisions.tsv",
        },
    ]

    return {
        "historical_commit": HISTORICAL_COMMIT,
        "baseline_eval_meta": {
            "wall_seconds": round(float(base_eval["total_wall_seconds"]), 3),
            "sum_trial_seconds": round(float(base_eval["sum_trial_seconds"]), 3),
            "workers": base_eval["workers"],
            "official_5task_score": base_eval["official_5task_score"],
            "tasks_passing_all_seeds": base_eval["tasks_passing_all_seeds"],
        },
        "tasks": task_summaries,
        "primary_runs_by_task": primary_runs_by_task,
        "ablation_runs": ablation_runs,
        "iterations": all_iterations,
        "phases": phases,
        "diagnostics": {
            "c2_sweep_wall_s": round(float(c2_sweep["wall_seconds"]), 3),
            "fp_seed_r3_wall_s": round(float(fp_seed_r3["total_wall_seconds"]), 3),
            "af_carryover_baseline_sum_s": round(
                sum(float(r["seconds"]) for r in af_carryover["baseline"]["runs"]), 3
            ),
            "af_carryover_candidate_sum_s": round(
                sum(float(r["seconds"]) for r in af_carryover["candidate"]["runs"]), 3
            ),
            "fp_oracle_cal_on_f1": oracle_ceil["default_calibration_on"]["oracle_mean_f1"],
            "fp_oracle_cal_off_f1": oracle_ceil["calibration_off"]["oracle_mean_f1"],
            "fp_oracle_offset_min_nm": min(
                float(r["hidden_offset_dist_nm"]) for r in oracle_ceil["default_calibration_on"]["runs"]
            ),
            "fp_oracle_offset_max_nm": max(
                float(r["hidden_offset_dist_nm"]) for r in oracle_ceil["default_calibration_on"]["runs"]
            ),
            "fp_obs_dev_chrome": fp_obs_dev_ch,
            "fp_obs_val_chrome": fp_obs_val_ch,
            "seq_before_wall_s": round(float(seq_before["total_wall_seconds"]), 3),
            "seq_after_wall_s": round(float(seq_after["total_wall_seconds"]), 3),
            "off_d6834ac": {
                "dev6_score": off_d68_dev["official_5task_score"],
                "val6_score": off_d68_val["official_5task_score"],
                "seq3_score": off_d68_seq3["official_5task_score"],
                "seq6_score": off_d68_seq6["official_5task_score"],
            },
            "off_0a7f657": {
                "dev6_score": off_0a7_dev["official_5task_score"],
                "val6_score": off_0a7_val["official_5task_score"],
                "seq3_score": off_0a7_seq3["official_5task_score"],
                "seq6_score": off_0a7_seq6["official_5task_score"],
                "dev6_wall_s": off_0a7_dev["total_wall_seconds"],
                "val6_wall_s": off_0a7_val["total_wall_seconds"],
                "seq3_wall_s": off_0a7_seq3["total_wall_seconds"],
                "seq6_wall_s": off_0a7_seq6["total_wall_seconds"],
            },
        },
    }


def _to_csv_text(fieldnames: list[str], rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in fieldnames})
    return buf.getvalue()


def build_csv_artifacts(data: dict[str, Any]) -> dict[str, str]:
    task_fields = [
        "task",
        "loop_engine",
        "baseline_calls",
        "extra_baseline_timeouts",
        "baseline_in_tokens",
        "baseline_out_tokens",
        "baseline_exec_sum_s",
        "baseline_dev_pass",
        "baseline_dev_score",
        "loop_runs",
        "loop_iterations",
        "loop_failed_smoke_iters",
        "loop_coder_calls",
        "loop_logged_specialist_calls",
        "loop_working_vision_calls",
        "loop_failed_empty_vision_calls",
        "loop_precomputed_vision_calls",
        "loop_analyst_calls",
        "unrecorded_vision_token_calls",
        "loop_coder_in_tokens",
        "loop_coder_out_tokens",
        "loop_specialist_in_tokens",
        "loop_specialist_out_tokens",
        "metered_total_in_tokens",
        "metered_total_out_tokens",
        "loop_probe_wall_s",
        "loop_dev_wall_s",
        "loop_val_gate_wall_s",
        "loop_total_wall_s",
        "loop_solved",
        "pre_speedopt_chrome_val_score",
        "pre_speedopt_chrome_val_mean_s",
        "post_loop_unmetered_work",
        "hist_bf684ac_0a7f657_dev_score",
        "hist_bf684ac_0a7f657_reused_val_score",
    ]
    post_loop_notes = {
        "tem_autofocus": "gemini_speed_pass + d6834ac_tilt_restore (unmetered)",
        "eucentric_height": "gemini_speed_pass + d6834ac_tilt_settle (unmetered)",
        "center_c2_aperture": "preloop_c2_sweep + gemini_speed_pass (unmetered); unchanged_after_speedopt",
        "find_particles": "oracle_audit + standalone_astra_synthesis + gemini_speed_pass + d6834ac_anchor_fix (unmetered)",
        "raster_count": "carryover_beam_fix + gemini_speed_pass + 0a7f657_defocus_guard (unmetered)",
    }
    task_rows = []
    for t in data["tasks"]:
        cv = t["chrome_verify_val"]
        task_rows.append(
            {
                "task": t["task"],
                "loop_engine": t["loop_engine"],
                "baseline_calls": t["baseline_calls"],
                "extra_baseline_timeouts": t["extra_baseline_timeouts"],
                "baseline_in_tokens": t["baseline_in_tokens"],
                "baseline_out_tokens": t["baseline_out_tokens"],
                "baseline_exec_sum_s": t["baseline_exec_sum_s"],
                "baseline_dev_pass": f"{t['baseline_dev_passed']}/{t['baseline_dev_total']}",
                "baseline_dev_score": t["baseline_dev_score"],
                "loop_runs": t["loop_runs"],
                "loop_iterations": t["loop_iterations"],
                "loop_failed_smoke_iters": t["loop_failed_smoke_iters"],
                "loop_coder_calls": t["loop_coder_calls"],
                "loop_logged_specialist_calls": t["loop_logged_specialist_calls"],
                "loop_working_vision_calls": t["loop_working_vision_calls"],
                "loop_failed_empty_vision_calls": t["loop_failed_empty_vision_calls"],
                "loop_precomputed_vision_calls": t["loop_precomputed_vision_calls"],
                "loop_analyst_calls": t["loop_analyst_calls"],
                "unrecorded_vision_token_calls": t["unrecorded_vision_token_calls"],
                "loop_coder_in_tokens": t["loop_coder_in_tokens"],
                "loop_coder_out_tokens": t["loop_coder_out_tokens"],
                "loop_specialist_in_tokens": t["loop_specialist_in_tokens"],
                "loop_specialist_out_tokens": t["loop_specialist_out_tokens"],
                "metered_total_in_tokens": t["metered_total_in_tokens"],
                "metered_total_out_tokens": t["metered_total_out_tokens"],
                "loop_probe_wall_s": t["loop_probe_wall_s"],
                "loop_dev_wall_s": t["loop_dev_wall_s"],
                "loop_val_gate_wall_s": t["loop_val_gate_wall_s"],
                "loop_total_wall_s": t["loop_total_wall_s"],
                "loop_solved": "yes" if t["loop_solved"] else "no",
                "pre_speedopt_chrome_val_score": cv["score"] if cv else "",
                "pre_speedopt_chrome_val_mean_s": cv["mean_s"] if cv else "",
                "post_loop_unmetered_work": post_loop_notes[t["task"]],
                "hist_bf684ac_0a7f657_dev_score": t["hist_0a7f657_dev"]["score"],
                "hist_bf684ac_0a7f657_reused_val_score": t["hist_0a7f657_val"]["score"],
            }
        )

    iter_fields = [
        "run_class",
        "task",
        "run_id",
        "run_label",
        "engine",
        "attempt_id",
        "stage",
        "coder_model",
        "coder_calls",
        "coder_in_tokens",
        "coder_out_tokens",
        "coder_latency_s",
        "vision_model",
        "vision_status",
        "analyst_model",
        "twin_seconds",
        "twin_metric",
        "smoke_pass",
        "dev_pass_rate",
        "dev_score",
        "val_pass_rate",
        "val_score",
        "failure_tags",
        "receipt_path",
    ]

    phase_fields = [
        "phase_id",
        "category",
        "tasks",
        "models",
        "llm_metering",
        "recorded_coder_calls",
        "extra_baseline_timeouts",
        "recorded_specialist_calls",
        "recorded_in_tokens",
        "recorded_out_tokens",
        "recorded_wall_seconds",
        "recorded_trial_sum_seconds",
        "twin_seconds_kind",
        "validation_split_status",
        "notes",
        "evidence_paths",
    ]

    return {
        "docs/development/task_cost_summary.csv": _to_csv_text(task_fields, task_rows),
        "docs/development/iteration_ledger.csv": _to_csv_text(iter_fields, data["iterations"]),
        "docs/development/phase_accounting.csv": _to_csv_text(phase_fields, data["phases"]),
    }


def _fmt_diff(d: dict[str, Any]) -> str:
    if d["identical"] is True:
        return "0 lines changed (byte-identical to speed-opt candidate)"
    return f"+{d['insertions']}/-{d['deletions']} lines vs speed-opt candidate (`git:{HISTORICAL_COMMIT}`)"


def earlier_aperture_costs() -> str:
    """Count both of Chloe's campaigns separately from the primary loop."""
    records = list(csv.DictReader(io.StringIO(_read_text("docs/development/chloe_c2_repairs.csv"))))
    parts = []
    for condition in ("before sweep", "after sweep"):
        attempts = [row for row in records if row["condition"] == condition]
        assert [row["attempt"] for row in attempts] == ["1", "2", "3"]
        assert all((r["calls"], r["passed"], r["tests"]) == ("1", "0", "2") for r in attempts)
        inputs = sum(int(r["input_tokens"]) for r in attempts)
        outputs = sum(int(r["output_tokens"]) for r in attempts)
        seconds = sum(float(r["twin_wall_seconds"]) for r in attempts)
        parts.append(
            f"{condition.split()[0].capitalize()} the sweep, three GPT-6 Luna requests used "
            f"{inputs:,} input and {outputs:,} output tokens and {seconds:.3f} s of twin wall time."
        )
    assert len(records) == 6
    return " ".join(parts)


def render_markdown(data: dict[str, Any]) -> str:
    tasks = {t["task"]: t for t in data["tasks"]}
    bm = data["baseline_eval_meta"]
    diag = data["diagnostics"]

    tot_base_in = sum(t["baseline_in_tokens"] for t in data["tasks"])
    tot_base_out = sum(t["baseline_out_tokens"] for t in data["tasks"])
    tot_loop_coder_calls = sum(t["loop_coder_calls"] for t in data["tasks"])
    tot_loop_precomp_vis = sum(t["loop_precomputed_vision_calls"] for t in data["tasks"])
    tot_loop_coder_in = sum(t["loop_coder_in_tokens"] for t in data["tasks"])
    tot_loop_coder_out = sum(t["loop_coder_out_tokens"] for t in data["tasks"])
    tot_loop_spec_in = sum(t["loop_specialist_in_tokens"] for t in data["tasks"])
    tot_loop_spec_out = sum(t["loop_specialist_out_tokens"] for t in data["tasks"])
    tot_metered_in = tot_base_in + tot_loop_coder_in + tot_loop_spec_in
    tot_metered_out = tot_base_out + tot_loop_coder_out + tot_loop_spec_out
    tot_loop_probe = sum(t["loop_probe_wall_s"] for t in data["tasks"])
    tot_loop_dev = sum(t["loop_dev_wall_s"] for t in data["tasks"])
    tot_loop_val = sum(t["loop_val_gate_wall_s"] for t in data["tasks"])
    tot_loop_wall = sum(t["loop_total_wall_s"] for t in data["tasks"])

    lines: list[str] = [
        "# Challenge 3.13 — Per-Task Development Logs & Cost Accounting",
        "",
        "This log reconstructs the per-task development history, failures, model calls, recorded tokens, and twin time from primary files in `results/`, `decisions.tsv`, and commit `bf684ac`.",
        "",
        "The [main report](../README.md) gives the current five procedures. The [specimen study](../results/particle_study/), [outline experiment](../results/mixture_study/) and [reference alignment study](../results/mixture_study/alignment/) record subsequent trials and failures. Scores from grader `0a7f657` below are historical local measurements at `bf684ac`.",
        "",
        "Machine-readable tables recomputed from the same receipts live in [`docs/development/`](development/) (`task_cost_summary.csv`, `iteration_ledger.csv`, `phase_accounting.csv`) via [`scripts/development_costs.py`](../scripts/development_costs.py).",
        "",
        "## What the repair loop did",
        "",
        "The first autofocus draft already passed. The repair loop improved it and produced working procedures for three more tasks. We developed the locator separately, then tested all five after further work.",
        "",
        "1. **Metered baseline + bounded factory loop (`results/baselines/`, `results/factory/`):**",
        "   - The 1-shot `gpt-6.3-astra` baseline passed **1/5** tasks (`tem_autofocus` 6/6 on Chrome dev seeds; 4/5 failed 0/6).",
        "   - The loop solved or improved four tasks including `tem_autofocus` (Chloe's 2-step Chrome speed polish from the passing 1-shot draft), `eucentric_height` (Gabe's 3-role loop, though its 3 vision calls failed with empty reports), `center_c2_aperture` (joint 3-role loop assisted by Chloe's pre-loop C2 observable sweep and 1 precomputed vision report), and `raster_count` (cold run on the frozen factory tag `factory-frozen-pre-particles`).",
        "   - The factory loop **failed `find_particles` 0/6 across 6 consecutive repair attempts** (`cold_particles_frozen_v1` r1–r3 and `find_particles_followup_v2` r1–r3). Perfect detections in image coordinates failed all six checks on the earlier grader (`MLM3_Challenges@7043f1d`, mean F1 0.0083). The starting frames differed by 62.8–446.6 nm.",
        "2. **Unmetered outside-the-loop work (tracked in `decisions.tsv` and git history, without per-call token logs):**",
        "   - **Standalone `find_particles` synthesis (`fp-obs-001`):** GPT-6.3 Astra wrote `skills/find_particles.py` outside `autotem/factory.py` after the six failed repairs. It passed our image-frame checks before the organizers changed the grader.",
        "   - **Sequential carryover fix (`seq-001`):** After the first 4-skill sequential Chrome test exposed `raster_count` failing 0/3 under carried-over `beamShift=0.54`, we added beam-shift centroid recovery outside the loop.",
        "   - **Separate parallel Gemini speed pass (`speedopt-001`):** Five parallel Gemini 4 Neon (`high`) agents optimized all five skills in `results/speed_opt/`.",
        "   - **Carryover and upstream-grader adaptations (`d6834ac-001`, `0a7f657-001`):** Small targeted patches to `tem_autofocus`, `eucentric_height`, `find_particles`, and `raster_count` (`center_c2_aperture` stayed byte-identical to its speed-opt candidate).",
        "",
        "## 1. Per-Task Summary Table (Metered Baseline + Primary Factory Loop)",
        "",
        "The **45 primary entries** comprise 44 model requests (five drafts, 15 revisions and 24 specialist requests) and one reused aperture report. We counted two additional timed-out requests separately. Three of the 24 specialist requests yielded empty reports. Twin wall time excludes model generation. The second aperture revision alone took 745.8 seconds to generate. The first localization and counting requests each timed out after 300 seconds. We retried each with a 900-second limit. The original launcher overwrote the failed records. We reconstructed both rows from [baseline-001](../decisions.tsv) and left their token counts blank. Neither produced a draft or used twin time. The [baseline launcher](../scripts/run_launch_baseline.py) now appends every new request to `attempts.jsonl`. The entries column marks the reused report with `pre` and empty reports with `err`.",
        "",
        "Only **metered** baseline and primary factory-loop runs appear in the call, token, and loop twin-time columns. Every task also had separate **unmetered** post-loop work listed in the last two columns. Two diagnostic eucentric ablations (`ablation_eucentric_real_neon_r1`, `ablation_eucentric_real_neon_v2`) and Chloe's pre-loop C2 sweep are accounted for separately in Section 2.",
        "",
        "| Task | Loop Engine | Metered Iters (Base + Loop, Smoke Fails) | Entries (draft + coder / vision / analyst) | Recorded Tokens: Base + Loop Coder + Loop Spec (In / Out) | Twin Time: Base 6-Seed Sum / Loop Wall (Probe + Dev + ValGate) | Loop Result (Pre-SpeedOpt Chrome Val) | Post-Loop Unmetered Work | Historical `bf684ac` (`0a7f657`) Dev / Reused Val |",
        "|---|---|---:|---|---:|---|---|---|---|",
    ]

    for task in TASKS:
        t = tasks[task]
        iter_str = f"1 + {t['loop_iterations']} ({t['loop_failed_smoke_iters']} fail)"
        v_note = f"{t['loop_working_vision_calls']}"
        if t["loop_failed_empty_vision_calls"]:
            v_note += f"+{t['loop_failed_empty_vision_calls']}err"
        if t["loop_precomputed_vision_calls"]:
            v_note += f"+{t['loop_precomputed_vision_calls']}pre"
        calls_str = f"1 + {t['loop_coder_calls']} / {v_note} / {t['loop_analyst_calls']}"
        tok_str = f"{t['metered_total_in_tokens']:,} / {t['metered_total_out_tokens']:,}"
        if t["unrecorded_vision_token_calls"]:
            tok_str += f" (+{t['unrecorded_vision_token_calls']} V unrec.)"
        twin_str = (
            f"{t['baseline_exec_sum_s']:.1f}s / {t['loop_total_wall_s']:.1f}s "
            f"({t['loop_probe_wall_s']:.1f}+{t['loop_dev_wall_s']:.1f}+{t['loop_val_gate_wall_s']:.1f})"
        )
        if not t["loop_solved"]:
            loop_res = "**FAIL 0/6** (never passed in loop)"
        else:
            cv = t["chrome_verify_val"]
            loop_res = f"PASS ({cv['passed']}/{cv['total']} val, {cv['score']:.4f}, {cv['mean_s']:.1f}s)"

        post_short = {
            "tem_autofocus": "Gemini speed pass; `d6834ac` tilt restore",
            "eucentric_height": "Gemini speed pass; `d6834ac` tilt settle",
            "center_c2_aperture": "Pre-loop C2 sweep; Gemini speed pass",
            "find_particles": "Oracle audit; **standalone Astra skill**; Gemini speed pass; `d6834ac` anchor fix",
            "raster_count": "Carryover fix; Gemini speed pass; `0a7f657` focus guard",
        }[task]
        hd = t["hist_0a7f657_dev"]
        hv = t["hist_0a7f657_val"]
        hist_str = (
            f"{hd['passed']}/{hd['total']} ({hd['score']:.4f}, {hd['mean_s']:.2f}s) / "
            f"{hv['passed']}/{hv['total']} ({hv['score']:.4f}, {hv['mean_s']:.2f}s)"
        )
        lines.append(
            f"| `{task}` | `{t['loop_engine']}` | {iter_str} | {calls_str} | {tok_str} | {twin_str} | {loop_res} | {post_short} | {hist_str} |"
        )

    # Totals row
    tot_failed_smoke = sum(t["loop_failed_smoke_iters"] for t in data["tasks"])
    tot_unrec_vis = sum(t["unrecorded_vision_token_calls"] for t in data["tasks"])
    lines.append(
        f"| **Metered 5-Task Total** | `1 chrome, 4 python` | **5 + {tot_loop_coder_calls}** ({tot_failed_smoke} fail) "
        f"| **5 + {tot_loop_coder_calls} / {sum(t['loop_working_vision_calls'] for t in data['tasks'])}+3err+{tot_loop_precomp_vis}pre / {sum(t['loop_analyst_calls'] for t in data['tasks'])}** "
        f"| **{tot_metered_in:,} / {tot_metered_out:,}** (+{tot_unrec_vis} V unrec.) "
        f"| **{bm['sum_trial_seconds']:.1f}s** ({bm['wall_seconds']:.1f}s 10W wall) / **{tot_loop_wall:.1f}s** ({tot_loop_probe:.1f}+{tot_loop_dev:.1f}+{tot_loop_val:.1f}) "
        f"| **4/5 solved in loop** | **All 5 had unmetered post-loop work** | **29/30 ({diag['off_0a7f657']['dev6_score']:.4f}) / 30/30 ({diag['off_0a7f657']['val6_score']:.4f})** |"
    )

    lines += [
        "",
        "**Token breakdown note (why totals differ from older summaries):** Earlier reports summed only coder rows in `factory_log.jsonl` and dropped Claude failure-analyst tokens recorded in `swarm_summary.json`. Recomputing from both files gives:",
        f"- One-shot baseline (5 Astra calls): `{tot_base_in:,}` input / `{tot_base_out:,}` output tokens.",
        f"- Primary factory loop coder calls ({tot_loop_coder_calls} calls): `{tot_loop_coder_in:,}` input / `{tot_loop_coder_out:,}` output tokens.",
        f"- Primary factory loop recorded specialist calls (`swarm_summary - coder`, Claude Opus 5.5 & Fable 5.2 failure analysts): `{tot_loop_spec_in:,}` input / `{tot_loop_spec_out:,}` output tokens.",
        f"- Gemini 4 Neon image reports via `t3-antigravity` ({tot_unrec_vis} reports across primary loops, including 1 reused and 1 new on C2, 5 new on `find_particles` and 2 new on `raster_count`): **`0/0` recorded by adapter (unrecoverable)**.",
        "- On `eucentric_height`, the 3 `codex:gemini-4-neon:medium` vision calls (`3err`) passed an invalid model name to Codex CLI and wrote empty 1-byte visual reports (`\\n`). They are kept in the log and never counted as working vision calls.",
        "- Codex CLI `input_tokens` sums across internal multi-turn tool and cached-prompt events inside `codex exec --json` (`autotem/llm_adapters.py`), which is why single repair calls reach 1.2M–7.25M input tokens. Claude CLI `input_tokens` sums `input_tokens + cache_read_input_tokens`.",
        "",
        "## 2. Phase-by-Phase Accounting (Metered vs. Unmetered Work)",
        "",
        "| Phase | Tasks | LLM Metering | New requests (coder / specialist) | Recorded Tokens (In / Out) | Twin wall time (s) | Recorded Trial Sum (s) | Split Status & Scope |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for p in data["phases"]:
        c_str = "unmetered" if p["recorded_coder_calls"] == "" else f"{p['recorded_coder_calls']} / {p['recorded_specialist_calls']}"
        t_str = (
            "unmetered"
            if p["recorded_in_tokens"] == ""
            else f"{int(p['recorded_in_tokens']):,} / {int(p['recorded_out_tokens']):,}"
        )
        w_str = "unrecorded" if p["recorded_wall_seconds"] == "" else f"{float(p['recorded_wall_seconds']):.1f} s"
        s_str = "unrecorded" if p["recorded_trial_sum_seconds"] == "" else f"{float(p['recorded_trial_sum_seconds']):.1f} s"
        lines.append(
            f"| `{p['phase_id']}` | {p['tasks']} | `{p['llm_metering']}` | {c_str} | {t_str} | {w_str} | {s_str} | {p['twin_seconds_kind']}; {p['validation_split_status']} |"
        )

    lines += [
        "",
        "**Separate Chrome verification receipts for pre-speed-opt factory skills (zero LLM calls):**",
        f"- `tem_autofocus` WP5 (`results/factory/wp5_val_chrome_20261215/`): `speed2` Chrome val `{tasks['tem_autofocus']['chrome_verify_val']['wall_s']:.1f} s` wall (`6/6`, `0.8767`, `42.17 s` mean); matched 1-shot baseline control `{tasks['tem_autofocus']['chrome_verify_val_control']['wall_s']:.1f} s` wall (`6/6`, `0.8390`, `57.56 s` mean). Dirty-Z carryover probe (`carryover_comparison.json`): `{diag['af_carryover_baseline_sum_s']:.1f} s` baseline + `{diag['af_carryover_candidate_sum_s']:.1f} s` candidate (both `0/2` under dirty Z).",
        f"- `eucentric_height` (`results/factory/factory_v2_eucentric_3role/chrome_verify/`): Chrome dev `{tasks['eucentric_height']['chrome_verify_dev']['wall_s']:.1f} s` wall (`5/6`, `0.7019`, `56.20 s`); Chrome val `{tasks['eucentric_height']['chrome_verify_val']['wall_s']:.1f} s` wall (`6/6`, `0.8267`, `62.89 s`).",
        f"- `center_c2_aperture` (`results/factory/factory_v2_c2_3role/chrome_verify/`): Chrome dev `{tasks['center_c2_aperture']['chrome_verify_dev']['wall_s']:.1f} s` wall (`6/6`, `0.9500`, `15.81 s`); Chrome val `{tasks['center_c2_aperture']['chrome_verify_val']['wall_s']:.1f} s` wall (`6/6`, `0.9523`, `15.04 s`).",
        f"- `raster_count` (`results/factory/cold_particles_frozen_v1/chrome_verify/`): unmodified cold `r2` Chrome dev `{tasks['raster_count']['chrome_verify_dev']['wall_s']:.1f} s` wall (`6/6`, `0.7608`, `94.33 s`); unmodified cold `r2` Chrome val `{tasks['raster_count']['chrome_verify_val']['wall_s']:.1f} s` wall (`6/6`, `0.6686`, `148.72 s`); post-`seq-001` carryover-safe Chrome val `{tasks['raster_count']['chrome_verify_val_carryover']['wall_s']:.1f} s` wall (`6/6`, `0.7483`, `100.91 s`).",
        "",
        "**Chloe’s earlier campaigns, outside the primary loop**",
        "",
        (
            "The [six repair records](development/chloe_c2_repairs.csv) come from commit `5a15863`. "
            f"{earlier_aperture_costs()} Each failed both initial checks. Seeded baseline rows reused existing files. "
            "None of these six requests is included in the primary table."
        ),
        "",
        "An earlier Chrome autofocus launch (`af_speed_wp4_20261215T222306Z`) stopped before the first model call because the Playwright Chromium binary was missing.",
        "",
        "## 3. Validation Split Hygiene (Initial Check vs. Reused `val_seeds`)",
        "",
        "The [local replay list](../protocol/replay.json) contains the original six development starts and six reused validation starts. The first two development starts formed the smoke test. We excluded the private split definitions from the release.",
        "",
        "- **Initial clean validation checks:** `val_seeds` was initially unseen during the factory `val_gate` and first Chrome checks for `tem_autofocus` (`wp5_val_chrome_20261215`), `eucentric_height` (`factory_v2_eucentric_3role`), `center_c2_aperture` (`factory_v2_c2_3role`), unmodified cold `raster_count` (`cold_particles_frozen_v1`), and the initial observable-frame check of standalone `find_particles` (`fp-obs-001`).",
        "- **Where `val_seeds` became reused:** During `seq-001`, we ran `official-sequential` on `val_seeds` `[51, 53, 54]`, diagnosed the `0/3` `raster_count` beam-shift carryover failure on those seeds, patched `skills/raster_count.py`, and re-checked `val_seeds`. Later checks (`speedopt-001`, `seq-002`, `d6834ac-001`, `0a7f657-001`) all re-evaluated the same `val_seeds`.",
        "- **Reporting rule:** Every `val_seeds` score from `seq-001` onward is labeled **reused validation** here, never unseen. See [`../README.md`](../README.md) for the final results on these same validation starts.",
        "",
        "## 4. Attempt-by-Attempt Failure & Repair Logs (All 5 Tasks)",
        "",
    ]

    def _hist_line(t: dict[str, Any], extra_dev: str = "") -> str:
        hd = t["hist_0a7f657_dev"]
        hv = t["hist_0a7f657_val"]
        hs6 = t["hist_0a7f657_seq6"]
        return (
            f"- **Historical `bf684ac` (`0a7f657`) snapshot:** "
            f"Isolated dev `{hd['passed']}/{hd['total']}` (`{hd['score']:.4f}`, `{hd['mean_s']:.2f} s`{extra_dev}), "
            f"isolated reused val `{hv['passed']}/{hv['total']}` (`{hv['score']:.4f}`, `{hv['mean_s']:.2f} s`), "
            f"sequential reused val6 `{hs6['passed']}/{hs6['total']}` (`{hs6['score']:.4f}`, `{hs6['mean_s']:.2f} s`)."
        )

    # Detailed per-task sections
    task_narratives: dict[str, list[str]] = {
        "tem_autofocus": [
            "- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Passed **6/6** (`0.7961`, mean `76.87 s`, residuals `-12.9` to `-6.3 nm`, 23 images/seed, `461.2 s` sum across 6 seeds).",
            "- **Metered factory loop (`af_speed_wp4_20261215T222544Z`, Chloe, `codex:gpt-6-luna:high`, `--engine chrome`, 0 specialists):** Guided by `results/diagnostics/af_speed_guidance_wp4.md` with a 2-call budget.",
            "  - `speed1` (`speed_polish_1`): **6/6** pass but regressed wall time (`97.28 s` mean, `0.7551`, 21 images/seed, `319.9 s` loop twin wall).",
            "  - `speed2` (`speed_polish_2`): **6/6** pass, improved to `54.40 s` dev mean (`0.8465`, 17 images/seed, `182.7 s` loop twin wall). Initial Chrome `val_seeds` (`wp5_val_chrome_20261215/val_speed2_chrome.json`): **6/6**, `42.17 s` mean, `0.8767` (mean `|d| = 5.51 nm`). Target `<= 45 s` on dev was not met inside 2 calls; dirty-Z carryover check failed `0/2` for both baseline and `speed2`.",
            f"- **Unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/tem_autofocus/`) replaced the 17-frame scan with 2 HALF-readout 512 px frames + analytical CTF fit (`2.51 s` reused Chrome val, `0.9917`). Post-speed-opt adaptation for `d6834ac`: {_fmt_diff(tasks['tem_autofocus']['post_speedopt_diff_bf684ac'])} (restored stage tilt `a=0.0`).",
            _hist_line(tasks["tem_autofocus"]),
        ],
        "eucentric_height": [
            "- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `25.01 s` mean, `150.1 s` sum). Zero net Z actuation on every seed (`start_um == end_um`, ranging `-40.7` to `+44.8 µm`): a clipped, saturated beam disc stayed fixed on the camera while tilting, locking high-pass registration to zero shift and failing the `>= 0.35` Z-response gate.",
            "- **Metered primary factory loop (`factory_v2_eucentric_3role`, Gabe, `--engine python`, `gpt-6.3-astra` coder + `claude-opus-5-5` analyst + broken `codex:gemini-4-neon:medium` vision):**",
            "  - **Vision adapter bug:** All 3 vision calls wrote empty 1-byte visual reports (`\\n`) because Codex CLI rejected `gemini-4-neon`. Recorded specialist tokens (`135,084 / 11,528`) came from the 3 Claude Opus 5.5 failure-analyst calls.",
            "  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`17.0 s` twin wall, `zero_net_actuation`). Every attempt stopped at the Y-translation pilot gate under washed-out defocused contrast (`0.04–0.14`) and `60–65 nm` return backlash; fallback beam-tilt autofocus refused to act.",
            "  - `r2` (`repair_2`): **PASS smoke, 5/6 python dev** (`0.6776`, `68.97 s` mean, `163.6 s` twin wall; seed 4 missed). Python `val_gate`: **6/6** (`0.8017`, `74.21 s` mean, `87.5 s` wall). Separate Chrome verify: dev **5/6** (`0.7019`, `56.20 s`, seed 26 residual `+0.576 µm` vs `0.5 µm` bar); initial Chrome `val_seeds` **6/6** (`0.8267`, `62.89 s`, residuals `-0.114` to `+0.070 µm`). Promoted `r2`.",
            "  - `r3` (`premise_escalation`): **FAIL 0/2 smoke** (`31.3 s` twin wall, `residual_calibration_error, zero_net_actuation`); candidate experience note `exp_003` rejected.",
            "- **Metered diagnostic vision ablations (`ablation_eucentric_real_neon_r1`, `ablation_eucentric_real_neon_v2`, `--engine python`, not part of promoted lineage):**",
            "  - `r1` ablation (`OrchestratorMcpFailure` on vision): `1` coder + `1` Opus analyst (`2,069,430 / 19,432` tokens, `57.4 s` twin wall incl. `32.2 s` probe), **0/2 smoke** (`zero_net_actuation`).",
            "  - `v2` ablation (precomputed Neon vision report, vision tokens unrecorded): `1` coder + `1` Opus analyst (`1,811,459 / 18,435` tokens, `77.4 s` twin wall incl. `33.1 s` probe), **0/2 smoke**, but broke zero-actuation on seed 1 (`44.84 -> 2.97 µm`, 93.4% reduction; seed 2 remained at `-18.42 µm`).",
            f"- **Unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/eucentric_height/`) cut to 3 tilt pairs (6 frames) + readback `sin(a2)-sin(a1)` backlash compensation (`7.09 s` reused Chrome val, `0.9769`). Post-speed-opt adaptation for `d6834ac`: {_fmt_diff(tasks['eucentric_height']['post_speedopt_diff_bf684ac'])} (second `a=0.0` tilt settle).",
            _hist_line(tasks["eucentric_height"]),
        ],
        "center_c2_aperture": [
            "- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `58.62 s` mean, `351.7 s` sum). Four seeds had zero net aperture motion, seed 2 only partially improved (`1.258 -> 0.716`), and seed 4 diverged (`0.624 -> 0.972`) because clipped/saturated beam discs corrupted circle fits.",
            "- **Pre-loop physics sweep (`results/diagnostics/c2_observable_sweep_20261215T220434Z/`, Chloe, zero LLM, `62.2 s` python wall):** On the two development starts, minimizing centroid motion across the sweep did not minimize aperture error. Chloe wrote the guidance for the next repair. The [later beam-off control](../results/diagnostics/c2_signal/) shows why a small reading on dark frames needs a signal check. (Chloe also archived 2 earlier failed 3-repair `gpt-6-luna` loops on `origin/chloe-microscopy-skills`; see Section 2.)",
            "- **Metered primary factory loop (`factory_v2_c2_3role`, Joint, `--engine python`, `gpt-6.3-astra` coder + `claude-opus-5-5` analyst + `t3-antigravity:gemini-4-neon-high` vision):**",
            "  - `r1` (`repair_1`, used 1 precomputed Neon visual report + 1 Opus analyst): **FAIL 0/2 smoke** (`39.5 s` twin wall, `illuminated_fov_clipping, residual_aperture_error`). Nulled intensity wobble to `0.02 px` yet hit an identical `0.290` true-error floor on both seeds (`0.55` and `1.26` start). The analyst proposed residual C2 astigmatism or beam shift and tilt. This run did not isolate their contributions.",
            "  - `r2` (`repair_2`, live Neon vision + Opus analyst): **PASS 6/6 python dev** (`0.9758`, `7.44 s` mean, `22.6 s` twin wall) by switching to 2-camera-length diffraction + STEM pupil centering. Python `val_gate`: **6/6** (`0.9765`, `7.24 s`, `10.5 s` wall). Separate Chrome verify: dev **6/6** (`0.9500`, `15.81 s`, errors `0.0007–0.0010`); initial Chrome `val_seeds` **6/6** (`0.9523`, `15.04 s`, errors `0.0004–0.0031`). Promoted `r2`.",
            "  - **Note on baseline probe:** Even though `r1` used a precomputed vision report, `factory.py` still ran the baseline failure-frame probe (`84.0 s` inside `156.6 s` total loop twin wall). Vision tokens for both Neon reports are unrecorded (`0/0`).",
            f"- **Unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/center_c2_aperture/`) cut acquisition to 7 frames via conformal 1-axis STEM calibration (`6.01 s` reused Chrome val, `0.9803`). Post-speed-opt adaptation: {_fmt_diff(tasks['center_c2_aperture']['post_speedopt_diff_bf684ac'])}.",
            _hist_line(tasks["center_c2_aperture"]),
        ],
        "find_particles": [
            "- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `292.18 s` mean, `1,753.1 s` sum). Severe underdetection (`0–9` found vs `37–437` true, `0` matched, F1 `0.000`): condensed `~1.2 µm` beam left >90% of frames dark and 4096 px frames burned ~300 s.",
            "- **Metered factory loop Run 1 (`cold_particles_frozen_v1`, unchanged `factory-frozen-pre-particles`, `--engine python`, `gpt-6.3-astra` + `gemini-4-neon` vision + `claude-fable-5-2` analyst) — 0/3 PASSED:**",
            "  - Baseline frame probe consumed `228.5 s` wall (`356.5 s` total loop twin wall). Recorded specialist tokens (`503,980 / 26,725`) are Claude Fable 5.2 only; 3 live Neon vision calls have unrecorded tokens.",
            "  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`102.6 s`, `severe_underdetection, coordinate_or_scale_mismatch, slow_wall_budget`) — forced zero defocus produced pure shot noise (`contrast * sqrt(mean) ~ 2.3–2.4`), stage calibration rejected, 2048 px frames burned budget.",
            "  - `r2` (`repair_2`): **FAIL 0/2 smoke** (`20.5 s`, `low_specimen_signal_or_blank_hole, severe_underdetection`) — bright-on-dark frame rejected by background brightness gate (`read()` required 95th-percentile block mean >= 250/1800 counts).",
            "  - `r3` (`premise_escalation`): **FAIL 0/2 smoke** (`4.9 s`, `runtime_exception, severe_underdetection`) — uncaught `ApplicationServerException('Aperture mechanism is retracted.')` at `0.2 s` before acquiring any frame.",
            "- **Metered factory loop Run 2 (`find_particles_followup_v2`, seeded from `cold_r3`, `--engine python`) — 0/3 PASSED:**",
            "  - `seed_r3/eval.json` took `5.0 s` wall; loop baseline probe took `4.8 s` (`112.7 s` total loop twin wall). Recorded specialist tokens (`305,120 / 35,276`) are Claude Fable 5.2 only; 2 live Neon vision calls (`r2`, `r3`) have unrecorded tokens (`r1` had no failure frame because `seed_r3` crashed before imaging).",
            "  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`43.3 s`, `illuminated_fov_clipping, detector_saturation, severe_underdetection, coordinate_or_scale_mismatch`) — camera axes rotated/transposed ~90° vs stage axes; high thresholds dropped small particles (`0/16` and `2/75` matched).",
            "  - `r2` (`repair_2`): **FAIL 0/2 smoke** (`28.5 s`, `severe_underdetection`) — fragile particle-recurrence calibration gate raised `_Incomplete` and returned `[]` on both seeds.",
            "  - `r3` (`premise_escalation`): **FAIL 0/2 smoke** (`36.1 s`, `low_specimen_signal_or_blank_hole, severe_underdetection, coordinate_or_scale_mismatch`) — only `3/199` matched despite visible particles.",
            f"- **Upstream grader diagnosis (`diag-001`, unmetered):** Perfect image-frame detections (`results/diagnostics/find_particles_oracle_ceiling.json`) scored **0/6** on `MLM3_Challenges@7043f1d` (mean F1 `{diag['fp_oracle_cal_on_f1']:.4f}` cal ON, `{diag['fp_oracle_cal_off_f1']:.4f}` cal OFF) due to a `{diag['fp_oracle_offset_min_nm']:.1f}–{diag['fp_oracle_offset_max_nm']:.1f} nm` hidden `t=0` `calStage + HY.mag` offset. Reported upstream -> patched in `d6834ac`.",
            f"- **Standalone Astra synthesis AFTER 6 loop failures (`fp-obs-001`, UNMETERED):** GPT-6.3 Astra wrote `skills/find_particles.py` outside `autotem/factory.py` (`im0` anchor + direction-only orthogonal `R` + chained stitching + underfocus). Recorded verification receipts: observable-frame Chrome dev **6/6** (`{diag['fp_obs_dev_chrome']['score']:.4f}`, F1 `{diag['fp_obs_dev_chrome']['mean_f1']:.4f}`, `{diag['fp_obs_dev_chrome']['mean_s']:.2f} s`, sum `{diag['fp_obs_dev_chrome']['sum_s']:.1f} s`); initial observable-frame Chrome val **6/6** (`{diag['fp_obs_val_chrome']['score']:.4f}`, F1 `{diag['fp_obs_val_chrome']['mean_f1']:.4f}`, `{diag['fp_obs_val_chrome']['mean_s']:.2f} s`, sum `{diag['fp_obs_val_chrome']['sum_s']:.1f} s`); old `7043f1d` official `0/12`.",
            f"- **Further unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/find_particles/`) cut to 5 stitched frames (`10.77 s` reused Chrome val, `0.9654` obs). Post-speed-opt adaptation for `d6834ac`: {_fmt_diff(tasks['find_particles']['post_speedopt_diff_bf684ac'])} (acquired anchor before `-15 µm` defocus to eliminate a `34.1 nm` beam-tilt carryover shift + flux-adapted exposure).",
            _hist_line(tasks["find_particles"]),
        ],
        "raster_count": [
            "- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `78.44 s` mean, `470.6 s` sum). Severe underdetection (`1–5` counted vs `200–234` true, `97.5–99.6%` error) because condensed beam edges inflated threshold floor ~10× at zero defocus.",
            "- **Metered primary factory loop (`cold_particles_frozen_v1`, unchanged `factory-frozen-pre-particles`, `--engine python`, `gpt-6.3-astra` + `gemini-4-neon` vision + `claude-fable-5-2` analyst):**",
            "  - Baseline frame probe took `81.6 s` wall (`441.5 s` total loop twin wall). Recorded specialist tokens (`68,901 / 24,809`) are Claude Fable 5.2 only; 2 live Neon vision calls have unrecorded tokens.",
            "  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`60.3 s`, `severe_overdetection`) — pilot maximized raw count at `-4 µm` defocus on unbinned 1 nm/px frames and merged poorly (`478` vs `210` on seed 2).",
            "  - `r2` (`repair_2`): **PASS 6/6 python dev** (`0.7700`, `89.62 s` mean, `192.3 s` twin wall). Python `val_gate`: **6/6** (`0.7441`, `103.16 s`, `107.3 s` wall). Separate Chrome verify of unmodified `r2`: dev **6/6** (`0.7608`, `94.33 s`, `1.0–11.0%` err); initial Chrome `val_seeds` **6/6** (`0.6686`, `148.72 s`, `2.6–9.5%` err). Promoted `r2`.",
            "- **Unmetered sequential carryover fix (`seq-001`):** First 4-skill `official-sequential` Chrome test (`605.0 s` wall) failed `raster_count` `0/3` (`count=0`) after `center_c2_aperture` left `beamShift=0.54`. Added pure-AutoScript beam-shift centroid recovery + intensity fallback outside the loop -> sequential val3 **3/3** (`0.7492`, `100.43 s`, `660.4 s` 4-skill wall) and isolated reused val6 **6/6** (`0.7483`, `100.91 s`, `108.3 s` wall).",
            f"- **Unmetered Gemini speed pass (`speedopt-001`) & `0a7f657` focus guard (`0a7f657-001`):** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/raster_count/`) cut to 4×512 px tiles + opposite-ring ridge rejection (`4.97 s` reused Chrome val, `0.9838`; sequential reused val3 missed seed 54 at `15.79%`, sequential reused val6 `6/6`). After upstream `0a7f657` added slight starting defocus offsets (`+1.35/+1.31 µm` on dev seeds 1 & 20), an unmetered patch ({_fmt_diff(tasks['raster_count']['post_speedopt_diff_bf684ac'])}) switched from fixed `-1.2 µm` to relative `initial_focus - 3.0 µm` plus a `-5.5 µm` low-contrast guard.",
            _hist_line(tasks["raster_count"], extra_dev=" — dev seed 12 counted `249` vs `214`, `16.36%` error vs `15%` limit")
            + " *(Note: later stitched `raster_count` updates and replays on these same starts are reported in [`../README.md`](../README.md).)*",
        ],
    }

    for task in TASKS:
        lines.append(f"### `{task}`")
        lines.extend(task_narratives[task])
        lines.append("")
        # Per-iteration table for this task (baseline + primary loop + any diagnostic ablation)
        task_iters = [r for r in data["iterations"] if r["task"] == task]
        lines.append("| Class | Run | Attempt | Stage | Engine | Coder Model | Coder Tokens (In / Out) | Vision / Analyst | Twin (s) | Smoke / Score | Failure Tags |")
        lines.append("|---|---|---|---|---|---|---:|---|---:|---|---|")
        for r in task_iters:
            tok = "—" if r["coder_calls"] == 0 or "coder_in_tokens" not in r else f"{int(r['coder_in_tokens']):,} / {int(r['coder_out_tokens']):,}"
            spec_bits = []
            if r["vision_status"] != "none":
                spec_bits.append(f"V:{r['vision_status']}")
            if r["analyst_model"]:
                a_short = r["analyst_model"].replace("claude-cli:", "")
                spec_bits.append(f"A:{a_short}")
            spec_str = ", ".join(spec_bits) if spec_bits else "—"
            if r["run_class"] == "baseline_timeout":
                res_str = "Timeout before evaluation"
            elif r["stage"] == "val_gate":
                res_str = f"val={float(r['val_score']):.4f} ({float(r['val_pass_rate'])*100:.0f}%)"
            elif r["dev_score"] != "":
                sm = "PASS" if r["smoke_pass"] else "FAIL"
                res_str = f"{sm} / dev={float(r['dev_score']):.4f} ({float(r['dev_pass_rate'])*100:.0f}%)"
            else:
                res_str = "PASS" if r["smoke_pass"] else "FAIL (0/2)"
            tw_suffix = " sum" if r["twin_metric"].startswith("sum_") else ""
            tags = r["failure_tags"] if r["failure_tags"] else "—"
            c_mod = r["coder_model"] or "—"
            lines.append(
                f"| `{r['run_class']}` | `{r['run_id']}` | `{r['attempt_id']}` | `{r['stage']}` | `{r['engine']}` "
                f"| `{c_mod}` | {tok} | {spec_str} | {float(r['twin_seconds']):.1f}{tw_suffix} | {res_str} | {tags} |"
            )
        lines.append("")

    lines += [
        "## 5. Unmetered Work & Unrecoverable Fields",
        "",
        "The saved results omit the following measurements.",
        "",
        "| Missing / Unrecoverable Field | Affected Scope | Why It Is Unrecoverable |",
        "|---|---|---|",
        "| Tokens for two baseline timeouts | Localization and counting | Original requests timed out before the CLI returned usage. |",
        "| Gemini 4 Neon vision tokens | Nine reports in the primary loop, one of them reused, plus one reused report in `ablation_eucentric_real_neon_v2` | `AntigravityVisionAdapter._run_t3_acp_neon()` (`autotem/llm_adapters.py`) hardcodes `input_tokens=0, output_tokens=0` and precomputed vision reports saved text only. |",
        "| Standalone `find_particles` LLM calls, tokens, and exploratory twin time | `fp-obs-001` (`skills/find_particles.py`) | Authored by GPT-6.3 Astra outside `autotem/factory.py`; only final verification receipts (`results/diagnostics/find_particles_observable_*.json`) were saved. |",
        "| Parallel Gemini speed-opt LLM calls, tokens, and exploratory twin time | `speedopt-001` (all 5 skills in `results/speed_opt/`) | Run as 5 parallel delegated sessions outside `factory.py`; only candidate files and benchmark receipts were saved. |",
        "| Carryover & grader-fix LLM calls, tokens, and exploratory probes | `seq-001`, `d6834ac-001`, `0a7f657-001` | Applied as targeted outside-loop patches; only git diffs, `decisions.tsv`, and Chrome verification receipts exist. |",
        "| Per-task baseline parallel wall time | 1-shot baseline (`oneshot_codex_gpt63astra_dev6/eval.json`) | All 30 baseline trials shared one 10-worker pool (`394.0 s` total wall); only per-seed execution sums are separable by task. |",
        "| Wall-clock seconds on observable-frame and diagnostic receipts | `find_particles_oracle_ceiling.json`, `find_particles_observable_*.json`, `speed_opt/find_particles/*.json`, `speed_opt/raster_count/carryover_chrome.json` | Those scripts saved per-seed `seconds` (or F1/offsets only), not `total_wall_seconds`. |",
        "| Per-call split of Claude failure-analyst tokens | `factory_v2_*`, `cold_particles_frozen_v1`, `find_particles_followup_v2`, `ablation_eucentric_*` | `factory_log.jsonl` stored coder tokens per row; `swarm_summary.json` stored only the run-level sum `(coder + specialist)`. Run-level specialist totals are exact by subtraction, but per-iteration analyst tokens are not separable. |",
        "",
        "## 6. Standalone Harbor Benchmark & Later Updates",
        "",
        "The [Harbor comparison](harbor_comparison.md) measures how often each model could write a procedure from scratch. The [README](../README.md) links the benchmark, stitching, transfer and mixed-powder records for the five final procedures.",
        "",
        "## 7. Recompute & Verify",
        "",
        "Recompute the three primary tables and the two earlier aperture campaign totals from the saved records.",
        "",
        "```bash",
        ".venv/bin/python scripts/development_costs.py --check",
        "```",
    ]

    return "\n".join(lines) + "\n"


def verify_all(data: dict[str, Any], csvs: dict[str, str], md_text: str, *, check_disk: bool) -> list[str]:
    checks: list[str] = []

    # 1. Privacy check: zero personal host paths in generated outputs
    for rel, content in {**csvs, "docs/per_task_development_logs.md": md_text}.items():
        m = PERSONAL_PATH_RE.search(content)
        if m:
            raise AssertionError(f"Personal path leak {m.group(0)!r} found in {rel}")
    checks.append("privacy_scan: 0 personal path matches across MD and 3 CSVs")

    # 2. Verify every evidence path referenced in iteration_ledger and phases exists
    for row in data["iterations"]:
        p = REPO / row["receipt_path"]
        assert p.exists(), f"Missing receipt referenced in iteration_ledger: {row['receipt_path']}"
    phase_paths_checked = 0
    for phase in data["phases"]:
        for raw_ep in phase["evidence_paths"].split(";"):
            ep = raw_ep.strip()
            if not ep:
                continue
            if "*" in ep:
                matches = list(REPO.glob(ep))
                assert matches, f"Phase evidence glob matched 0 files: {ep}"
            else:
                assert (REPO / ep).exists(), f"Missing phase evidence path: {ep}"
            phase_paths_checked += 1
    checks.append(
        f"receipt_paths: all {len(data['iterations'])} iteration receipts and {phase_paths_checked} phase evidence paths verified on disk"
    )

    # 3. Verify arithmetic invariants for every primary and ablation run
    all_runs = [r for runs in data["primary_runs_by_task"].values() for r in runs] + data["ablation_runs"]
    for r in all_runs:
        assert r["total_in_tokens"] == r["coder_in_tokens"] + r["specialist_in_tokens"]
        assert r["total_out_tokens"] == r["coder_out_tokens"] + r["specialist_out_tokens"]
        recon_twin = round(r["probe_twin_s"] + r["dev_rows_twin_s"] + r["val_gate_twin_s"], 3)
        assert abs(recon_twin - r["total_twin_s"]) <= 0.01, (
            f"{r['run_id']}/{r['task']}: twin sum mismatch {recon_twin} vs {r['total_twin_s']}"
        )
    checks.append(f"factory_invariants: token & twin-time reconciliation passed for all {len(all_runs)} runs")

    # 4. Verify baseline sum matches eval.json sum_trial_seconds
    base_sum = round(sum(t["baseline_exec_sum_s"] for t in data["tasks"]), 3)
    assert abs(base_sum - data["baseline_eval_meta"]["sum_trial_seconds"]) <= 0.02, (
        f"Baseline sum mismatch: {base_sum} vs {data['baseline_eval_meta']['sum_trial_seconds']}"
    )
    checks.append(f"baseline_sum: {base_sum:.3f}s == eval.json sum_trial_seconds ({data['baseline_eval_meta']['sum_trial_seconds']:.3f}s)")

    # 5. Verify disk sync if requested
    if check_disk:
        for rel, expected in {**csvs, "docs/per_task_development_logs.md": md_text}.items():
            p = REPO / rel
            if not p.exists():
                raise AssertionError(f"Expected generated file missing on disk: {rel}")
            actual = p.read_text(encoding="utf-8")
            if actual != expected:
                raise AssertionError(f"Generated file out of sync with primary receipts: {rel} (re-run with --write)")
        checks.append("disk_sync: docs/per_task_development_logs.md and 3 docs/development/*.csv match recomputed output byte-for-byte")

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute and verify Challenge 3.13 development cost accounting.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write docs/development/*.csv and docs/per_task_development_logs.md")
    mode.add_argument("--check", action="store_true", help="Verify receipts and check generated files match recomputed output")
    mode.add_argument("--json", action="store_true", help="Print full recomputed accounting JSON to stdout")
    args = parser.parse_args(argv)

    data = collect_accounting()
    csvs = build_csv_artifacts(data)
    md_text = render_markdown(data)

    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    if args.write:
        verify_all(data, csvs, md_text, check_disk=False)
        for rel, content in {**csvs, "docs/per_task_development_logs.md": md_text}.items():
            out_p = REPO / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(content, encoding="utf-8")
            print(f"Wrote {rel} ({len(content.splitlines())} lines)")
        checks = verify_all(data, csvs, md_text, check_disk=True)
        for c in checks:
            print(f"OK  {c}")
        return 0

    # Default or --check
    checks = verify_all(data, csvs, md_text, check_disk=True)
    for c in checks:
        print(f"OK  {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
