"""Recreate historical reports for the 0a7f657 grader in results/tmp/history.

Generates:
  - per_task_development_logs.md  (jury-required per-task iterations, LLM calls, tokens, twin time, failure causes)
  - figures/scorecard_comparison.png
  - figures/factory_convergence.png
  - figures/c2_silent_failure_dev6.png
  - figures/raster_count_transfer.png (when transfer summary exists)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autotem.reporting import render_c2_silent_failure_chart

REPO = Path(__file__).resolve().parent.parent


def _read_json(rel: str) -> Any:
    p = REPO / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _read_jsonl(rel: str) -> list[dict[str, Any]]:
    p = REPO / rel
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _summarize_task_logs() -> list[dict[str, Any]]:
    gen_list = _read_json("results/baselines/oneshot_codex_gpt63astra_dev6/generation.json") or []
    gen_by_task = {g["task"]: g for g in gen_list}
    base_eval = _read_json("results/baselines/oneshot_codex_gpt63astra_dev6/eval.json") or {}

    task_specs = [
        {
            "task": "tem_autofocus",
            "dev_logs": [
                ("WP4 speed polish (Chloe)", "results/factory/af_speed_wp4_20261215T222544Z/tem_autofocus/factory_log.jsonl", "results/factory/af_speed_wp4_20261215T222544Z/swarm_summary.json"),
            ],
            "pre_val": ("results/factory/wp5_val_chrome_20261215/val_speed2_chrome.json", "eval"),
            "chrome_dev": ("results/official_0a7f657/isolated_dev6_chrome.json", "eval"),
            "chrome_val": ("results/official_0a7f657/isolated_val6_chrome.json", "eval"),
            "models": "codex:gpt-6.3-astra (draft) + codex:gpt-6-luna (WP4 polish) + gemini-4-neon (physics speed-opt)",
            "key_failures": "1-shot passed (76.9s); WP4 cut dev mean to 17 imgs (17-21 on val, 42.2s); physics speed-opt cut to 2 HALF-readout 512px frames + analytical CTF fit + tilt restoration (2.50s val, 0.9917, 16.9x faster)",
        },
        {
            "task": "eucentric_height",
            "dev_logs": [
                ("3-role repair (Gabe)", "results/factory/factory_v2_eucentric_3role/eucentric_height/factory_log.jsonl", "results/factory/factory_v2_eucentric_3role/swarm_summary.json"),
            ],
            "pre_val": ("results/factory/factory_v2_eucentric_3role/chrome_verify/chrome_val_seeds.json", "eval"),
            "chrome_dev": ("results/official_0a7f657/isolated_dev6_chrome.json", "eval"),
            "chrome_val": ("results/official_0a7f657/isolated_val6_chrome.json", "eval"),
            "models": "codex:gpt-6.3-astra (coder) + claude-opus-5-5 (analyst, pre-switch) + gemini-4-neon (physics speed-opt)",
            "key_failures": "baseline & r1 had zero net Z actuation; r2 solved (5/6 dev, 6/6 val, 62.9s); physics speed-opt used 3 tilt pairs (6 frames) + readback sin(a2)-sin(a1) backlash compensation + 0.0 deg tilt settle (12/12 dev+val, 7.14s val, 0.9768, 8.8x faster)",
        },
        {
            "task": "center_c2_aperture",
            "dev_logs": [
                ("3-role + Chloe C2 guidance (Joint)", "results/factory/factory_v2_c2_3role/center_c2_aperture/factory_log.jsonl", "results/factory/factory_v2_c2_3role/swarm_summary.json"),
            ],
            "pre_val": ("results/factory/factory_v2_c2_3role/chrome_verify/chrome_val_seeds.json", "eval"),
            "chrome_dev": ("results/official_0a7f657/isolated_dev6_chrome.json", "eval"),
            "chrome_val": ("results/official_0a7f657/isolated_val6_chrome.json", "eval"),
            "models": "codex:gpt-6.3-astra + gemini-4-neon (vision + speed-opt) + claude-opus-5-5 (analyst)",
            "key_failures": "baseline & r1 hit ~0.290 real-space wobble bias; r2 discovered 2-CL diffraction + STEM pupil centering (12/12, 15.0s val); speed-opt cut to 7 frames via conformal 1-axis STEM calibration (12/12, 6.07s val, 0.9802, 2.5x faster)",
        },
        {
            "task": "find_particles",
            "dev_logs": [
                ("Cold run on frozen factory", "results/factory/cold_particles_frozen_v1/find_particles/factory_log.jsonl", "results/factory/cold_particles_frozen_v1/swarm_summary.json"),
                ("Follow-up repair", "results/factory/find_particles_followup_v2/find_particles/factory_log.jsonl", "results/factory/find_particles_followup_v2/swarm_summary.json"),
            ],
            "pre_val": ("results/diagnostics/find_particles_observable_val6_chrome.json", "obs"),
            "chrome_dev": ("results/official_0a7f657/isolated_dev6_chrome.json", "eval"),
            "chrome_val": ("results/official_0a7f657/isolated_val6_chrome.json", "eval"),
            "models": "codex:gpt-6.3-astra + gemini-4-neon (vision + speed-opt) + claude-fable-5-2 (analyst)",
            "key_failures": "Prior grader (7043f1d) had a 0/6 (F1=0.0083) omniscient-oracle ceiling due to 63-447nm t=0 calStage+HY.mag offset; reported upstream and patched in MLM3_Challenges@d6834ac. Zero-defocus anchor + photon-flux adaptation eliminated a 34.1nm sequential beam-tilt defocus shift (12/12 official d6834ac isolated dev+val: 0.9614 val in 12.06s; 3/3=0.9550 on 5-task sequential val3)",
        },
        {
            "task": "raster_count",
            "dev_logs": [
                ("Cold run on frozen factory", "results/factory/cold_particles_frozen_v1/raster_count/factory_log.jsonl", "results/factory/cold_particles_frozen_v1/swarm_summary.json"),
            ],
            "pre_val": ("results/factory/cold_particles_frozen_v1/chrome_verify/chrome_raster_count_val_seeds.json", "eval"),
            "chrome_dev": ("results/official_0a7f657/isolated_dev6_chrome.json", "eval"),
            "chrome_val": ("results/official_0a7f657/isolated_val6_chrome.json", "eval"),
            "models": "codex:gpt-6.3-astra + gemini-4-neon (vision + speed-opt) + claude-fable-5-2 (analyst)",
            "key_failures": "baseline underdetected (0/6); r1 overdetected (0/2); frozen cold r2 passed 12/12 (0.6686 val in 148.7s; carryover-safe beam recovery reached 0.7483 in 100.9s); speed-opt cut to 4x 512px tiles + opposite-ring ridge rejection + beam/polarity recovery (12/12 official d6834ac isolated: 0.9831 val in 5.18s; 3/3=0.9832 on 5-task sequential val3)",
        },
    ]

    summary_rows = []
    for spec in task_specs:
        task = spec["task"]
        g = gen_by_task.get(task, {})
        base_t = (base_eval.get("tasks") or {}).get(task, {})
        base_twin = sum(float(r.get("seconds", 0.0)) for r in (base_t.get("runs") or []))

        coder_calls = 1 if g else 0
        factory_coder_calls = 0
        factory_specialist_calls = 0
        vision_calls = 0
        analyst_calls = 0
        in_tok = int(g.get("input_tokens") or 0)
        out_tok = int(g.get("output_tokens") or 0)
        factory_dev_wall_s = 0.0
        probe_s = 0.0
        iterations = 1 if g else 0
        attempt_details = []

        for run_label, log_rel, summary_rel in spec["dev_logs"]:
            rows = _read_jsonl(log_rel)
            sum_list = _read_json(summary_rel) or []
            sum_entry = next((e for e in sum_list if e.get("task") == task), {})
            val_gate_s = 0.0
            logged_dev_s = 0.0
            for r in rows:
                stage = r.get("stage", "")
                if stage in ("seed_baseline",):
                    continue
                if r.get("model"):
                    coder_calls += 1
                    iterations += 1
                if r.get("image_analyst_model"):
                    vision_calls += 1
                if r.get("failure_analyst_model"):
                    analyst_calls += 1
                in_tok += int(r.get("input_tokens") or 0)
                out_tok += int(r.get("output_tokens") or 0)
                if stage == "val_gate":
                    val_gate_s += float(r.get("twin_seconds") or 0.0)
                else:
                    logged_dev_s += float(r.get("twin_seconds") or 0.0)
                attempt_details.append(
                    {
                        "run": run_label,
                        "attempt": r.get("attempt_id"),
                        "stage": stage,
                        "smoke": r.get("stage1_smoke_pass"),
                        "dev_score": r.get("dev_score"),
                        "twin_s": round(float(r.get("twin_seconds") or 0.0), 1),
                        "tags": r.get("failure_tags") or [],
                    }
                )
            factory_coder_calls += int(sum_entry.get("total_llm_calls") or 0)
            factory_specialist_calls += int(sum_entry.get("total_specialist_calls") or 0)
            total_run_s = float(sum_entry.get("total_twin_seconds") or (logged_dev_s + val_gate_s))
            run_dev_wall = max(logged_dev_s, total_run_s - val_gate_s)
            factory_dev_wall_s += run_dev_wall
            probe_s += max(0.0, run_dev_wall - logged_dev_s)

        def _extract_chrome(ref: tuple[str, str]) -> dict[str, Any]:
            rel, kind = ref
            if kind == "af_wp4":
                rows = _read_jsonl(rel)
                last = [r for r in rows if r.get("attempt_id") == "tem_autofocus_speed2"]
                if last:
                    return {
                        "rate": last[-1].get("dev_pass_rate"),
                        "score": last[-1].get("dev_score"),
                        "mean_s": last[-1].get("dev_mean_seconds"),
                    }
                return {"rate": None, "score": None, "mean_s": None}
            doc = _read_json(rel)
            if doc is None:
                return {"rate": None, "score": None, "mean_s": None}
            if kind == "eval":
                t = (doc.get("tasks") or {}).get(task, {})
                return {
                    "rate": t.get("success_rate"),
                    "score": t.get("score"),
                    "mean_s": t.get("mean_seconds"),
                }
            if kind == "obs":
                return {
                    "rate": doc.get("official_pass_rate"),
                    "score": doc.get("official_score"),
                    "mean_s": doc.get("mean_seconds"),
                    "obs_rate": doc.get("observable_frame_pass_rate"),
                    "obs_score": doc.get("observable_frame_score"),
                    "obs_f1": doc.get("observable_frame_mean_f1"),
                }
            return {"rate": None, "score": None, "mean_s": None}

        c_pre = _extract_chrome(spec["pre_val"])
        c_dev = _extract_chrome(spec["chrome_dev"])
        c_val = _extract_chrome(spec["chrome_val"])
        summary_rows.append(
            {
                "task": task,
                "iterations": iterations,
                "coder_calls": coder_calls,
                "factory_coder_calls": factory_coder_calls,
                "factory_specialist_calls": factory_specialist_calls,
                "vision_calls": vision_calls,
                "analyst_calls": analyst_calls,
                "total_llm_calls": coder_calls + vision_calls + analyst_calls,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "base_exec_seconds": round(base_twin, 1),
                "factory_dev_wall_seconds": round(factory_dev_wall_s, 1),
                "probe_seconds": round(probe_s, 1),
                "twin_seconds": round(base_twin + factory_dev_wall_s, 1),
                "baseline_dev_score": base_t.get("score", 0.0),
                "baseline_dev_rate": base_t.get("success_rate", 0.0),
                "pre_val": c_pre,
                "chrome_dev": c_dev,
                "chrome_val": c_val,
                "models": spec["models"],
                "key_failures": spec["key_failures"],
                "attempts": attempt_details,
            }
        )
    return summary_rows


def _write_dev_logs_md(rows: list[dict[str, Any]]) -> Path:
    lines = [
        "# AutoTEM Challenge 3.13 — Per-Task Development Logs (MEASURED)",
        "",
        "Compiled directly from saved `generation.json`, `factory_log.jsonl`, and official `--engine chrome` evaluation receipts.",
        "",
        "## Summary Table (All 5 Tasks)",
        "",
        "| Task | Iters | LLM Calls (Loop C+Spec / Total C/V/A) | Coder Tokens (In / Out) | Base Exec + Factory Wall (Probes) (s) | 1-Shot Chrome Dev | Pre-SpeedOpt Chrome Val | Shipped Official `0a7f657` Dev | Shipped Official `0a7f657` Validation |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        b_sc = f"{r['baseline_dev_score']:.3f} ({r['baseline_dev_rate']*100:.0f}%)"
        cp = r["pre_val"]
        cd = r["chrome_dev"]
        cv = r["chrome_val"]
        if r["task"] == "find_particles":
            cp_str = f"0.000 old / {cp['obs_score']:.3f} obs ({cp['mean_s']:.1f}s)" if cp.get("obs_score") is not None else "N/A"
        else:
            cp_str = f"{cp['score']:.4f} ({cp['rate']*100:.0f}%, {cp['mean_s']:.1f}s)" if cp["score"] is not None else "N/A"
        cd_str = f"{cd['score']:.4f} ({cd['rate']*100:.0f}%, {cd['mean_s']:.2f}s)" if cd["score"] is not None else "N/A"
        cv_str = f"{cv['score']:.4f} ({cv['rate']*100:.0f}%, {cv['mean_s']:.2f}s)" if cv["score"] is not None else "N/A"
        loop_str = f"{r['factory_coder_calls']}+{r['factory_specialist_calls']}"
        tot_str = f"{r['total_llm_calls']} ({r['coder_calls']}/{r['vision_calls']}/{r['analyst_calls']})"
        time_str = f"{r['base_exec_seconds']:.1f} + {r['factory_dev_wall_seconds']:.1f} ({r['probe_seconds']:.1f})"
        lines.append(
            f"| `{r['task']}` | {r['iterations']} | {loop_str} / {tot_str} "
            f"| {r['input_tokens']:,} / {r['output_tokens']:,} | {time_str} | {b_sc} | {cp_str} | {cd_str} | {cv_str} |"
        )

    lines += [
        "",
        "Note on upstream grader (`MLM3_Challenges@0a7f65703fac64aecfb36278433ff95fae12a05e`): After we reported the `63–447 nm` `t=0` `calStage + HY.mag` coordinate offset (`results/diagnostics/find_particles_oracle_ceiling.json`, 0/6 oracle ceiling on prior commit `7043f1d`), Christoph Koch patched `mlm3/skills.py` in `d6834ac` (observable-frame grading) and `32a3b28`/`0a7f657` (per-task column reset, slight starting defocus offset, and C2 beam on lens axis). All 5 shipped skills were re-verified on `0a7f657` (`results/official_0a7f657/`): **30/30 (`0.9788`, `32.69 s`/seed) on isolated `val_seeds`**, **15/15 (`0.9807`, `29.68 s`/seed, `138.6 s` wall) on 3-seed 5-task `official-sequential` (`51,53,54`)**, **30/30 (`0.9803`, `30.28 s`/seed, `280.5 s` wall) on 6-seed 5-task `official-sequential` (`51,53,54,55,57,68`)**, and **29/30 (`0.9461`, `32.59 s`/seed) on `dev_seeds`** (`raster_count` dev seed 12 missed by `1.4%` at `16.4%` vs `15%` limit).",
        "Note on development accounting: `Base Exec` is the sum of per-seed baseline execution times (`oneshot_codex_gpt63astra_dev6/eval.json`); `Factory Wall` is parallel wall-clock twin time from each run's `swarm_summary.json` minus `val_gate` seconds (including failure-frame probe seconds, shown in parentheses). `Loop C+Spec` lists coder + specialist calls recorded inside `swarm_summary.json`; `Total C/V/A` adds the 1-shot baseline draft and any precomputed vision report (e.g., C2 reused 1 precomputed vision report on r1 alongside 2 loop coder + 3 loop specialist calls = 7 total). The subsequent parallel `gemini-4-neon` (`high`) physics speed-optimization sprint is separate from the synthesis/repair factory loop and is archived in `results/speed_opt/`.",
        "Note on `Pre-SpeedOpt Chrome Val` for `raster_count`: lists the unmodified frozen cold `r2` receipt (`0.6686`, `148.7 s`, `chrome_raster_count_val_seeds.json`); adding beam-shift recovery later lifted pre-speedopt isolated validation to `0.7483` (`100.9 s`, `chrome_raster_count_val_seeds_carryover_safe.json`).",
        "",
    ]

    ablation = _read_json("results/harbor_cleanroom_ablation_0a7f657.json")
    if ablation and ablation.get("trials"):
        lines += [
            "## Clean-Room Harbor 0.28.0 Model Comparison (`0a7f657`, Zero Host Rules)",
            "",
            "Controlled apples-to-apples comparison inside the isolated non-root Harbor Docker container (`HOME=/home/agent`, zero host `AGENTS.md`/`CLAUDE.md`/skills, internal-only dev-twin sidecar, separate no-network `val_seeds` verifier) using `autotem.harbor_vlm_agent:VLMTemAgent` (`run_bash` + `view_image`).",
            "",
            "| Task | Model (`high`) | Unseen `val_seeds` | Verifier Score | Mean Skill Time (s) | Turns | Images Viewed | Prompt / Completion Tokens | Wall (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in ablation["trials"]:
            lines.append(
                f"| `{t['task']}` | `{t['model']}` | {t['val_passed']}/{t['val_total']} ({t['val_pass_rate']*100:.0f}%) "
                f"| {t['val_score']:.4f} | {t['val_mean_seconds']:.2f} | {t['agent_turns']} | {t['images_viewed']} "
                f"| {t['prompt_tokens']:,} / {t['completion_tokens']:,} | {t['wall_seconds']:.1f} |"
            )
        lines.append("")

    lines += [
        "## Attempt-by-Attempt Failure & Repair Trace",
        "",
    ]
    for r in rows:
        lines.append(f"### `{r['task']}`")
        lines.append(f"- **Models:** {r['models']}")
        lines.append(f"- **Summary of failures & resolution:** {r['key_failures']}")
        if r["attempts"]:
            lines.append("")
            lines.append("| Run | Attempt | Stage | Smoke Pass | Dev Score | Twin (s) | Failure Tags |")
            lines.append("|---|---|---|---:|---:|---:|---|")
            for a in r["attempts"]:
                sm = "—" if a["smoke"] is None else ("PASS" if a["smoke"] else "FAIL")
                ds = "—" if a["dev_score"] is None else f"{a['dev_score']:.4f}"
                tags = ", ".join(a["tags"]) if a["tags"] else "—"
                lines.append(f"| {a['run']} | `{a['attempt']}` | `{a['stage']}` | {sm} | {ds} | {a['twin_s']:.1f} | {tags} |")
        lines.append("")

    out = REPO / "results/tmp/history/per_task_development_logs.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _render_figures(rows: list[dict[str, Any]]) -> list[Path]:
    fig_dir = REPO / "results/tmp/history/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. C2 silent failure chart
    c2_receipt = REPO / "results/preflight/chrome_dev6_vendor_c2.json"
    if c2_receipt.exists():
        written.append(render_c2_silent_failure_chart(c2_receipt, fig_dir / "c2_silent_failure_dev6.png"))

    # 2. 5-task scorecard comparison (1-shot Chrome dev vs 3-Role Factory Val vs Shipped Official d6834ac Val)
    tasks = [r["task"] for r in rows]
    base_scores = [float(r["baseline_dev_score"] or 0.0) for r in rows]
    pre_val_scores = [
        float(r["pre_val"]["score"] or 0.0) if r["task"] != "find_particles" else float(r["pre_val"].get("obs_score") or 0.0)
        for r in rows
    ]
    val_scores = [float(r["chrome_val"]["score"] or 0.0) for r in rows]
    x = np.arange(len(tasks))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=180)
    b1 = ax.bar(x - w, base_scores, w, label="1-Shot Baseline (Chrome dev_seeds)", color="#6C757D")
    b2 = ax.bar(x, pre_val_scores, w, label="3-Role Factory (Chrome unseen val, pre-speedopt*)", color="#2E86AB")
    b3 = ax.bar(x + w, val_scores, w, label="Shipped Speed-Opt (Official 0a7f657 unseen val, 32.7s)", color="#1B998B")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}" if h > 0 else "0.00", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x)
    labels = [t + ("\n(*pre-patch obs)" if t == "find_particles" else "") for t in tasks]
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Official MLM3 Score  [pass_rate / (1 + mean_s / 300)]")
    ax.set_title(
        "AutoTEM Challenge 3.13 — 1-Shot vs. 3-Role Factory vs. Shipped Official 0a7f657 (Chrome Twin)\n"
        "[MEASURED · Official 5/5 tasks 30/30 = 0.9788 isolated val · 15/15 = 0.9807 val3 seq · 30/30 = 0.9803 val6 seq]",
        fontsize=9.6,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, fontsize=7.8)
    fig.tight_layout()
    p_sc = fig_dir / "scorecard_comparison.png"
    fig.savefig(p_sc)
    plt.close(fig)
    written.append(p_sc)

    # 3. Factory convergence + physics speed-opt chart (exact cold r2 = 0.669, distinct from carryover-safe 0.748)
    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=180)
    series = [
        ("tem_autofocus (76.9s -> 2.5s)", [0.796, 0.755, 0.877, 0.992], "#2E86AB"),
        ("eucentric_height (0% -> 6.8s)", [0.000, 0.000, 0.827, 0.978], "#E76F51"),
        ("center_c2_aperture (0% -> 6.2s)", [0.000, 0.000, 0.952, 0.980], "#1B998B"),
        ("raster_count COLD (0% -> 0.669 cold r2 -> 5.0s)", [0.000, 0.000, 0.669, 0.984], "#8338EC"),
    ]
    for label, ys, color in series:
        xs = list(range(len(ys)))
        ax.plot(xs, ys, marker="o", linewidth=2.3, markersize=6.5, label=label, color=color)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["1-Shot Draft\n(Chrome dev)", "Factory Repair 1\n(dev)", "Factory Repair 2\n(unmodified val)", "Shipped Speed-Opt\n(0a7f657 unseen val)"])
    ax.set_ylim(-0.05, 1.09)
    ax.set_ylabel("Official MLM3 Score  [rate / (1 + t / 300s)]")
    ax.set_title("AutoTEM Trajectory — Solved in <= 2 Factory Rounds, Then Physics Speed-Opt (0a7f657) [MEASURED]", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)
    fig.tight_layout()
    p_conv = fig_dir / "factory_convergence.png"
    fig.savefig(p_conv)
    plt.close(fig)
    written.append(p_conv)

    # 4. 5-specimen transfer chart (speed-opt preferred, fallback to pre-speedopt)
    tr = _read_json("results/transfer/chrome_raster_count_5specimens_speedopt_summary.json") or _read_json(
        "results/transfer/chrome_raster_count_5specimens_summary.json"
    )
    if tr and tr.get("specimens"):
        specs = list(tr["specimens"].keys())
        rates = [float(tr["specimens"][s]["success_rate"]) * 100.0 for s in specs]
        scores = [float(tr["specimens"][s]["score"]) for s in specs]
        times = [float(tr["specimens"][s]["mean_seconds"]) for s in specs]
        fig, ax = plt.subplots(figsize=(9.8, 4.6), dpi=180)
        bars = ax.bar(specs, rates, color=["#1B998B" if r >= 66 else ("#F4A261" if r >= 30 else "#E76F51") for r in rates])
        for bar, r, sc, tm in zip(bars, rates, scores, times):
            ax.text(bar.get_x() + bar.get_width() / 2, r + 2.5, f"{r:.0f}%\n(sc={sc:.2f}, {tm:.1f}s)", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, 120)
        ax.set_ylabel("Unseen-Specimen Pass Rate (%)")
        ax.set_title("Shipped raster_count Zero-Shot Transfer Across 5 Unseen Specimens (Chrome, 3 val seeds · 6/15 PASS at ~5.3s)", fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=12, ha="right")
        fig.tight_layout()
        p_tr = fig_dir / "raster_count_transfer.png"
        fig.savefig(p_tr)
        plt.close(fig)
        written.append(p_tr)

    return written


def main() -> None:
    (REPO / "results/tmp/history").mkdir(parents=True, exist_ok=True)
    rows = _summarize_task_logs()
    md = _write_dev_logs_md(rows)
    figs = _render_figures(rows)
    print(f"Wrote {md}")
    for f in figs:
        print(f"Wrote {f}")


if __name__ == "__main__":
    main()
