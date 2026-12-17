"""Automated Franco-grade figures and diagnostic micrograph rendering from saved JSON receipts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OFF_CENTER_RE = re.compile(r"off_center_distance=([0-9.eE+-]+)")
QUALITY_RE = re.compile(r"quality=([A-Za-z]+)")


def render_c2_silent_failure_chart(c2_receipt_path: Path, out_png: Path) -> Path:
    """Plot AutoScript's reported C2 offset vs real physical error from a saved JSON receipt."""
    doc = json.loads(c2_receipt_path.read_text(encoding="utf-8"))
    runs = doc["tasks"]["center_c2_aperture"]["runs"]
    prov = doc.get("provenance", "MEASURED")
    engine = doc.get("engine", "chrome")

    seeds = [f"Seed {r['seed']}" for r in runs]
    reported_nm = []
    true_nm = []
    qualities = []
    for r in runs:
        vr = str((r.get("returned") or {}).get("vendor_result", ""))
        m_off = OFF_CENTER_RE.search(vr)
        m_q = QUALITY_RE.search(vr)
        rep_nm = float(m_off.group(1)) * 1e9 if m_off else 0.0
        # 1 simulator unit = 20 um = 20,000 nm (tem_twin3/handlers.py:50-54)
        end_sim = float((r.get("check_details") or {}).get("end", 0.0))
        reported_nm.append(rep_nm)
        true_nm.append(end_sim * 20_000.0)
        qualities.append(m_q.group(1) if m_q else "?")

    n_pass = sum(1 for r in runs if r.get("ok"))
    x = np.arange(len(seeds))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.8, 5.0), dpi=160)
    b1 = ax.bar(x - w / 2, reported_nm, w, label="Reported beam-centroid offset (API output, nm)", color="#2E86AB")
    b2 = ax.bar(x + w / 2, true_nm, w, label="Simulated C2 aperture error (grader metric, nm)", color="#D1495B")
    ax.axhline(200.0, color="#1B998B", linestyle="--", linewidth=1.8, label="Grader pass bar on red series (0.01 = 200 nm)")

    ax.set_yscale("log")
    ax.set_ylim(5, max(max(true_nm, default=1000.0) * 5.0, 40_000.0))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(Twin API: {q})" for s, q in zip(seeds, qualities)], fontsize=9)
    ax.set_ylabel("Offset / Error (nm, log scale — distinct metrics)")
    ax.set_title(
        f"EDMORE TEM Twin: Built-in C2 Centering Reports 'Good' on {sum(1 for q in qualities if q == 'Good')}/{len(runs)} Seeds, "
        f"Passes Grader on {n_pass}/{len(runs)}\n"
        f"[{prov} · engine={engine} · {len(runs)} dev seeds · beam-centroid criterion vs. aperture-position grader]",
        fontsize=10.5,
        fontweight="bold",
        pad=28,
    )
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        frameon=True,
        fontsize=8.2,
    )

    for rect, val in zip(b1, reported_nm):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.18, f"{val:.0f} nm", ha="center", va="bottom", fontsize=7.5)
    for rect, val in zip(b2, true_nm):
        ratio = val / 200.0
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val * 1.18,
            f"{val:,.0f} nm\n({ratio:.1f}x)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#9E1F32",
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_scorecard_comparison(arm_reports: dict[str, Path], out_png: Path) -> Path:
    """Plot 5-task official scores side-by-side across named evaluation arms."""
    tasks = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
    arms = list(arm_reports.keys())
    matrix = []
    for arm in arms:
        doc = json.loads(arm_reports[arm].read_text(encoding="utf-8"))
        matrix.append([float(doc.get("tasks", {}).get(t, {}).get("score", 0.0)) for t in tasks])

    x = np.arange(len(tasks))
    w = 0.78 / max(len(arms), 1)
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    palette = ["#6C757D", "#3A86FF", "#2A9D8F", "#E76F51", "#8338EC"]
    for idx, (arm, scores) in enumerate(zip(arms, matrix)):
        offset = (idx - (len(arms) - 1) / 2) * w
        bars = ax.bar(x + offset, scores, w, label=arm, color=palette[idx % len(palette)])
        for bar, sc in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.02, f"{sc:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=15, ha="right")
    ax.set_ylabel("Official MLM3 Task Score  [rate / (1 + t/300s)]")
    ax.set_title("AutoTEM Challenge 3.13 — 5-Task Scorecard Comparison", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_factory_convergence(factory_logs: dict[str, Path], out_png: Path) -> Path:
    """Plot score & pass progress vs LLM repair iteration across tasks (HU Berlin jury metric)."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=160)
    for task, log_path in factory_logs.items():
        if not log_path.exists():
            continue
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        xs = list(range(1, len(rows) + 1))
        ys = [
            float(r.get("dev_score") if r.get("dev_score") is not None else r.get("smoke_score") or 0.0)
            for r in rows
        ]
        tot_twin = sum(float(r.get("twin_seconds") or 0.0) for r in rows)
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=f"{task} ({len(rows)} LLM calls, {tot_twin:.0f}s twin)")

    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Factory Iteration (1 = One-Shot Draft, 2-3 = Repair, 4 = Premise Escalation)")
    ax.set_ylabel("Dev Score  [rate / (1 + t/300s)]")
    ax.set_title("AutoTEM Skill Factory — Convergence & Resource Efficiency", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def save_micrograph_panel(
    images: list[tuple[str, np.ndarray]],
    title: str,
    out_png: Path,
) -> Path:
    """Save a crisp side-by-side BM-Ceta micrograph panel for failure diagnosis or video frames."""
    n = max(len(images), 1)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), dpi=150)
    if n == 1:
        axes = [axes]
    for ax, (label, arr) in zip(axes, images):
        a = np.asarray(arr, dtype=np.float64)
        lo, hi = np.percentile(a, [1, 99]) if a.size else (0.0, 1.0)
        if hi <= lo:
            hi = lo + 1.0
        ax.imshow(a, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
