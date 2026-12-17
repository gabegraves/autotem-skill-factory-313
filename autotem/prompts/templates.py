"""Prompt builders for 1-shot baseline, bounded diagnostic repair, and specialist analysts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CONTRACT_PATH = Path(__file__).resolve().parent / "autoscript_contract.md"

TASK_BRIEFS: dict[str, str] = {
    "tem_autofocus": (
        "Task: tem_autofocus. The specimen (Au on holey carbon at ~200 kx) starts defocused by "
        "0.5 to 3.0 um in either direction (and stage Z may carry prior state). Bring the objective "
        "to Gaussian focus (|effective defocus| < 50 nm) quickly and reliably. Return {'defocus_m': float}."
    ),
    "eucentric_height": (
        "Task: eucentric_height. The stage starts with an unknown eucentric-height Z error (potentially "
        "tens of microns). Measure and set stage Z so that tilting alpha produces minimal specimen shift "
        "(|eucentric error| < 0.5 um), then restore alpha=0.0. Return {'stage_z_m': float}."
    ),
    "center_c2_aperture": (
        "Task: center_c2_aperture. The C2 condenser aperture starts off-center. Center the physical C2 "
        "aperture cleanly across spread and converged illumination (aperture misalignment < 0.01). "
        "Return {'c2_position_m': [x_m, y_m]}."
    ),
    "find_particles": (
        "Task: find_particles. Given params size_nm=[min, max] and aspect=[min, max], locate all matching "
        "particles inside the 6x6 um square (+/-3 um in stage X and Y) around the starting stage position. "
        "Account for camera-to-stage rotation and stage motion errors. Return {'positions_nm': [[x_nm, y_nm], ...]}."
    ),
    "raster_count": (
        "Task: raster_count. Given params region_nm=[x0, y0, x1, y1] (~2x2 um in stage nm), tile the region "
        "with overlapping images, suppress carbon-support edges, deduplicate particles across tile borders, "
        "and return {'count': int} within <=15% of the true count."
    ),
}

# General microscopy control engineering principles (zero simulator internals):
# derived from AutoScriptCopilot, EM-Skills, CryoAnalysisBench, OpticsLab, and AILA.
CONTROL_ENGINEERING_PRINCIPLES = (
    "## Experimental Control Principles\n"
    "1. **Pilot calibration & state sanity first:** Before main sweeps or particle detection, verify illuminated "
    "specimen coverage (check that the beam actually fills the analysis ROI rather than leaving dark unilluminated "
    "corners whose stationary beam edge dominates registration), check exposure/saturation, and calibrate live "
    "pixel-to-stage scale/rotation or response gain empirically.\n"
    "2. **Backtracking instead of dead-end bailout:** If a pilot measurement fails (dark/clipped beam, blank carbon "
    "hole, saturated camera, near-zero registration shift, or poor fit), backtrack by adjusting magnification, "
    "illumination spread, tilt/step size, or cropping strictly inside the bright illuminated interior — never "
    "silently refine a bogus estimate or exit with zero actuation when a large physical error remains.\n"
    "3. **Orthogonal physical verification:** Never trust a single vendor auto-routine status flag or a single scalar "
    "metric on its own; verify convergence with an independent physical check (e.g., residual tilt-induced specimen "
    "shift, beam center stability across spread vs. converged C2 intensity, or independent focus bracketing).\n"
    "4. **Wall-time discipline:** Remember score = success_rate / (1 + mean_seconds / 300). Prefer fast 512x512 "
    "low-exposure frames for coarse search/calibration and reserve higher resolution or extra frames only where needed."
)


def build_oneshot_prompt(
    task: str,
    physics_hint: str = "",
    experience_notes: list[str] | None = None,
) -> str:
    """Build the clean 1-shot baseline prompt for a task (zero simulator internals)."""
    if task not in TASK_BRIEFS:
        raise KeyError(f"Unknown task '{task}'")
    contract = CONTRACT_PATH.read_text(encoding="utf-8").strip()
    parts = [
        contract,
        "",
        "## Target Task",
        TASK_BRIEFS[task],
    ]
    if physics_hint.strip():
        parts.extend(["", "## Experimental Microscopy Guidance", physics_hint.strip()])
    if experience_notes:
        notes_md = "\n".join(f"- {n}" for n in experience_notes)
        parts.extend(["", "## Validated Physical Experience Notes (Prior Runs)", notes_md])
    parts.extend([
        "",
        "Return ONLY a single fenced ```python ... ``` block containing the complete skill file.",
    ])
    return "\n".join(parts)


def build_image_analyst_prompt(
    task: str,
    failure_tags: list[str],
    image_stats: list[dict[str, Any]],
) -> str:
    """Prompt for the dedicated multimodal micrograph analyst (Gemini 4 Neon / vision fallback)."""
    return "\n".join([
        f"# TEM Micrograph Failure Inspection (`{task}`)",
        "",
        "You are a senior electron microscopist inspecting a contact sheet of BM-Ceta frames captured during a failed autonomous TEM skill run.",
        f"Automated failure tags observed: `{failure_tags}`.",
        "",
        "Per-frame detector summary:",
        "```json",
        json.dumps(image_stats[:8], indent=2, default=float),
        "```",
        "",
        "Inspect the attached PNG panel carefully and return a concise structured report (<= 200 words) covering:",
        "1. **Illumination & FOV geometry:** Does the electron beam fill the frame, or is there a dark unilluminated border / circular beam disc / clipped aperture edge?",
        "2. **Specimen & contrast cues:** What features are visible (Au/MgO/ZnO particles, needles, holey carbon edges, blank hole, Fresnel fringes, strong defocus blur, saturation)?",
        "3. **Frame-to-frame motion / focus change:** Do specimen features visibly shift, sharpen, or stay masked by a stationary beam edge across frames?",
        "4. **Actionable optical fix:** What concrete optical change (magnification, beam spread/intensity, cropping inside bright interior, exposure, or tilt/step size) will give clean specimen signal?",
    ])


def build_failure_analyst_prompt(
    task: str,
    previous_code: str,
    diagnostics: list[dict[str, Any]],
    trajectory_summaries: list[dict[str, Any]],
    failure_tags: list[str],
    visual_report: str = "",
) -> str:
    """Prompt for the opposite-family failure analyst & PhysHow experience-note extractor (Claude Fable 5.2)."""
    parts = [
        f"# Opposite-Family Failure Audit & Physical Diagnosis (`{task}`)",
        "",
        "You are an independent TEM physics auditor diagnosing why an automated Python skill failed on the digital twin.",
        f"Aggregated automated failure tags: `{failure_tags}`.",
        "",
        "## Structured Trajectory Telemetry (Failing Seeds)",
        "```json",
        json.dumps(trajectory_summaries[:4], indent=2, default=float),
        "```",
    ]
    if visual_report.strip():
        parts.extend([
            "",
            "## Multimodal Micrograph Analyst Report",
            visual_report.strip(),
        ])
    parts.extend([
        "",
        "## Failing Skill Code",
        "```python",
        previous_code.strip(),
        "```",
        "",
        "Return a concise JSON object (inside a ```json ... ``` fence) with EXACT keys:",
        "- `root_cause`: 1-2 sentences explaining the exact physical or algorithmic mechanism that caused failure.",
        "- `broken_assumption`: the single most damaging false premise in the code.",
        "- `orthogonal_check`: what independent physical measurement should verify convergence or trigger backtracking.",
        "- `repair_plan`: 3-5 concrete, numbered implementation changes (zero simulator internals, AutoScript + numpy/scipy/skimage only).",
        "- `experience_note`: ONE crisp reusable 1-sentence physical rule (<= 30 words) that generalizes to unseen seeds and related TEM tasks.",
    ])
    return "\n".join(parts)


def build_repair_prompt(
    task: str,
    previous_code: str,
    diagnostics: list[dict[str, Any]],
    attempt_num: int,
    premise_escalation: bool = False,
    *,
    physics_hint: str = "",
    failure_tags: list[str] | None = None,
    trajectory_summaries: list[dict[str, Any]] | None = None,
    visual_report: str = "",
    failure_analysis: str = "",
    experience_notes: list[str] | None = None,
    speed_optimize: bool = False,
) -> str:
    """Build a bounded repair prompt from structured evaluator diagnostics + specialist analysis."""
    compact = []
    for d in diagnostics:
        compact.append({
            "seed": d.get("seed"),
            "ok": d.get("ok"),
            "seconds": d.get("seconds"),
            "error": d.get("error"),
            "check_error": d.get("check_error"),
            "check_details": d.get("check_details"),
            "failure_tags": d.get("failure_tags"),
            "metrics_before": d.get("metrics_before"),
            "metrics_after": d.get("metrics_after"),
            "stage_before": d.get("stage_before"),
            "stage_after": d.get("stage_after"),
            "returned": d.get("returned"),
            "n_calls": (d.get("trace_summary") or {}).get("n_calls"),
            "n_images": (d.get("trace_summary") or {}).get("n_images"),
            "image_stats_head": ((d.get("trace_summary") or {}).get("images") or [])[:4],
        })

    if speed_optimize:
        mode_note = (
            "SPEED-ACCURACY PARETO OPTIMIZATION ROUND: The previous skill already passed 100% of dev seeds, "
            "but its wall time reduces score = 1 / (1 + mean_seconds / 300). Cut unnecessary acquisitions, "
            "frame size, or exposure time while preserving 100% reliability and physical verification."
        )
    elif premise_escalation:
        mode_note = (
            "TWO-STRIKE PREMISE ESCALATION: Two consecutive repairs failed the same gate. "
            "Do NOT tweak constants. Explicitly discard the broken physical/coordinate assumption identified below "
            "and implement a fundamentally sound empirical calibration + backtracking strategy."
        )
    else:
        mode_note = (
            f"Bounded Repair Turn {attempt_num}/2: Diagnose the root physical or API failure from the structured "
            "experimental measurements below and fix it cleanly."
        )

    parts = [
        f"# Repair Request for `{task}`",
        "",
        mode_note,
        "",
        CONTROL_ENGINEERING_PRINCIPLES,
    ]
    if physics_hint.strip():
        parts.extend(["", "## Experimental Microscopy Guidance", physics_hint.strip()])
    if failure_tags:
        parts.extend(["", f"## Automated Physical Failure Tags\n`{failure_tags}`"])
    if visual_report.strip():
        parts.extend(["", "## Multimodal Micrograph Inspection (Failure Frames)", visual_report.strip()])
    if failure_analysis.strip():
        parts.extend(["", "## Independent Physics Failure Analysis", failure_analysis.strip()])
    if experience_notes:
        notes_md = "\n".join(f"- {n}" for n in experience_notes)
        parts.extend(["", "## Validated Physical Experience Notes", notes_md])

    parts.extend([
        "",
        "## Structured Evaluation Diagnostics (Dev Seeds)",
        "```json",
        json.dumps(compact, indent=2, default=float),
        "```",
    ])
    if trajectory_summaries:
        parts.extend([
            "",
            "## Key Trajectory Events (Sample Failing Seed)",
            "```json",
            json.dumps(trajectory_summaries[:2], indent=2, default=float),
            "```",
        ])

    parts.extend([
        "",
        "## Previous Skill Code",
        "```python",
        previous_code.strip(),
        "```",
        "",
        "Remember: delivered skills must contain ZERO LLM calls, ZERO network calls, and ZERO twin.*/microscope.service access.",
        "Return ONLY a single fenced ```python ... ``` block containing the repaired complete skill file.",
    ])
    return "\n".join(parts)
