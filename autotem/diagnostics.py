"""Experimental feedback diagnostics, failure-frame rendering, and validated physical experience notes.

Implements the PhysHow / OpticsLab / AutoScriptCopilot feedback layer:
- Deterministic physical failure classification from structured trial traces
- Compact trajectory extraction (lens/stage/aperture moves paired with camera stats)
- Failure-frame PNG contact sheets for multimodal micrograph inspection
- Validation-gated physical experience notes (`ExperienceBank`)
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _is_close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def classify_failure_modes(task: str, run_record: dict[str, Any]) -> list[str]:
    """Classify physical and API failure modes from one evaluated trial record."""
    if run_record.get("ok"):
        tags: list[str] = []
        if float(run_record.get("seconds") or 0.0) > 45.0:
            tags.append("slow_wall_budget")
        return tags

    tags = []
    err = str(run_record.get("error") or "")
    check_err = str(run_record.get("check_error") or "")
    if "Stage-0 compliance" in err:
        tags.append("stage0_compliance_violation")
        return tags
    if err or check_err:
        tags.append("runtime_exception")

    det = run_record.get("check_details") or {}
    mb = run_record.get("metrics_before") or {}
    ma = run_record.get("metrics_after") or {}
    sb = run_record.get("stage_before") or {}
    sa = run_record.get("stage_after") or {}
    ts = run_record.get("trace_summary") or {}
    imgs = list(ts.get("images") or [])

    if int(ts.get("n_images") or 0) == 0 and not err:
        tags.append("no_images_acquired")

    # Image-level optical/detector cues
    if imgs:
        contrasts = [float(im.get("contrast", 0.0)) for im in imgs]
        sat_fracs = [float(im.get("saturated_frac", 0.0)) for im in imgs]
        means = [float(im.get("mean", 0.0)) for im in imgs]
        p99_ratios = [
            float(im.get("p99", 0.0)) / max(float(im.get("mean", 0.0)), 1e-6)
            for im in imgs
        ]
        # Beam disc much smaller than FOV -> dark zero background + bright spot -> contrast >> 2 and p99 >> mean
        if any(c > 2.5 and r > 8.0 and float(im.get("min", 1.0)) <= 1.0 for c, r, im in zip(contrasts, p99_ratios, imgs)):
            tags.append("illuminated_fov_clipping")
        if any(sf > 0.005 for sf in sat_fracs):
            tags.append("detector_saturation")
        if all(c < 0.03 for c in contrasts) or all(m < 50.0 for m in means):
            tags.append("low_specimen_signal_or_blank_hole")

    # Task-specific actuation / physical outcome checks
    if task == "eucentric_height":
        s_um = det.get("start_um", mb.get("eucentricZ_um"))
        e_um = det.get("end_um", ma.get("eucentricZ_um"))
        if s_um is not None and e_um is not None:
            if _is_close(s_um, e_um, tol=1e-3):
                tags.append("zero_net_actuation")
            elif abs(float(e_um)) > abs(float(s_um)) + 0.5:
                tags.append("wrong_direction_or_divergence")
            elif abs(float(e_um)) >= 0.5:
                tags.append("residual_calibration_error")
        if sa.get("a_deg") is not None and abs(float(sa["a_deg"])) > 0.25:
            tags.append("unrestored_stage_tilt")

    elif task == "center_c2_aperture":
        s_err = det.get("start", mb.get("c2Aperture"))
        e_err = det.get("end", ma.get("c2Aperture"))
        if s_err is not None and e_err is not None:
            if _is_close(s_err, e_err, tol=1e-4):
                tags.append("zero_net_actuation")
            elif float(e_err) > float(s_err) + 0.02:
                tags.append("wrong_direction_or_divergence")
            elif float(e_err) >= 0.01:
                tags.append("residual_aperture_error")
        bs_b = mb.get("beamShift")
        bs_a = ma.get("beamShift")
        if bs_b is not None and bs_a is not None and float(bs_a) < float(bs_b) * 0.5 and (e_err is None or float(e_err) >= 0.05):
            tags.append("beam_shift_confounded_with_aperture")

    elif task == "tem_autofocus":
        d_nm = det.get("defocus_nm", ma.get("defocus_nm"))
        d0_nm = mb.get("defocus_nm")
        if d_nm is not None:
            if d0_nm is not None and _is_close(d_nm, d0_nm, tol=1.0):
                tags.append("zero_net_actuation")
            elif d0_nm is not None and abs(float(d_nm)) > abs(float(d0_nm)) + 50.0:
                tags.append("wrong_direction_or_divergence")
            elif abs(float(d_nm)) >= 50.0:
                tags.append("focus_minimum_missed")

    elif task == "find_particles":
        n_true = int(det.get("true", 0) or 0)
        n_found = int(det.get("found", 0) or 0)
        n_matched = int(det.get("matched", 0) or 0)
        if n_true > 0 and n_found < max(1, int(0.25 * n_true)):
            tags.append("severe_underdetection")
        elif n_true > 0 and n_found > int(2.5 * n_true):
            tags.append("severe_overdetection")
        if n_found >= 5 and n_matched == 0:
            tags.append("coordinate_or_scale_mismatch")

    elif task == "raster_count":
        n_true = int(det.get("true", 0) or 0)
        n_cnt = int(det.get("count", -1) or -1)
        if n_cnt < 0:
            tags.append("missing_or_invalid_count")
        elif n_true > 0 and n_cnt < int(0.5 * n_true):
            tags.append("severe_underdetection")
        elif n_true > 0 and n_cnt > int(1.5 * n_true):
            tags.append("severe_overdetection")

    if float(run_record.get("seconds") or 0.0) > 60.0:
        tags.append("slow_wall_budget")

    # Preserve order while deduplicating
    return list(dict.fromkeys(tags))


def extract_trajectory_summary(run_record: dict[str, Any]) -> dict[str, Any]:
    """Build a compact structured trajectory summary from a trial's proxy trace."""
    ts = run_record.get("trace_summary") or {}
    calls = list(ts.get("calls_head") or []) + list(ts.get("calls_tail") or [])
    imgs = list(ts.get("images") or [])

    events: list[dict[str, Any]] = []
    for c in calls:
        path = str(c.get("path") or "")
        op = c.get("op")
        if "acquire_camera_image" in path:
            im = c.get("image") or {}
            events.append({
                "t_s": c.get("t_s"),
                "event": "image",
                "px_nm": im.get("pixel_size_nm"),
                "mean": im.get("mean"),
                "max": im.get("max"),
                "contrast": im.get("contrast"),
                "sat": im.get("saturated_frac"),
            })
        elif any(k in path for k in ("stage.", "defocus", "magnification", "aperture", "beam_shift", "intensity")):
            events.append({
                "t_s": c.get("t_s"),
                "event": f"{op}:{path.replace('m.', '')}",
                "val": c.get("value") if op == "set" else c.get("args"),
            })

    img_contrasts = [float(im.get("contrast", 0.0)) for im in imgs]
    img_px = sorted({round(float(im["pixel_size_nm"]), 4) for im in imgs if im.get("pixel_size_nm") is not None})
    return {
        "seed": run_record.get("seed"),
        "ok": bool(run_record.get("ok")),
        "seconds": run_record.get("seconds"),
        "n_calls": ts.get("n_calls", 0),
        "n_images": ts.get("n_images", 0),
        "pixel_sizes_nm_seen": img_px,
        "contrast_range": [round(min(img_contrasts), 4), round(max(img_contrasts), 4)] if img_contrasts else None,
        "metrics_before": run_record.get("metrics_before"),
        "metrics_after": run_record.get("metrics_after"),
        "stage_before": run_record.get("stage_before"),
        "stage_after": run_record.get("stage_after"),
        "check_details": run_record.get("check_details"),
        "returned": run_record.get("returned"),
        "key_events": events[:24],
    }


def render_failure_panel(
    frames: list[dict[str, Any]],
    title: str,
    out_png: Path,
    max_panels: int = 6,
) -> Path | None:
    """Render captured failure micrographs (with contrast + zero-coverage overlay) for multimodal vision."""
    if not frames:
        return None
    if len(frames) > max_panels:
        idxs = np.linspace(0, len(frames) - 1, max_panels, dtype=int)
        chosen = [frames[int(i)] for i in dict.fromkeys(idxs.tolist())]
    else:
        chosen = list(frames)

    n = len(chosen)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), dpi=130)
    axes_list = list(np.atleast_1d(axes).ravel())

    for ax, fr in zip(axes_list, chosen):
        arr = np.asarray(fr["array"], dtype=np.float64)
        zero_frac = float(np.mean(arr <= 1.0)) if arr.size else 0.0
        # Use robust percentile scaling so faint specimen detail AND bright beam edges are both visible.
        pos = arr[arr > 0]
        if pos.size > 16:
            lo = float(np.percentile(arr, 1))
            hi = float(np.percentile(arr, 99.5))
        else:
            lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            hi = lo + 1.0
        ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi)
        st = fr.get("stats") or {}
        px = st.get("pixel_size_nm")
        px_str = f"{px:.2f} nm/px" if isinstance(px, (int, float)) else "px=?"
        ax.set_title(
            f"#{fr.get('frame_idx', '?')} t={fr.get('t_s', '?')}s | {px_str}\n"
            f"mean={st.get('mean', 0):.0f} c={st.get('contrast', 0):.2f} dark={zero_frac*100:.0f}%",
            fontsize=8.5,
        )
        ax.axis("off")

    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=10.5, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


class ExperienceBank:
    """Validation-gated physical experience notes store (PhysHow pattern)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.notes: list[dict[str, Any]] = []
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self.notes = raw
            except Exception:
                self.notes = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.notes, indent=2) + "\n", encoding="utf-8")

    def add_candidate(
        self,
        *,
        task: str,
        note: str,
        failure_tags: list[str],
        source_attempt: str,
        analyst_model: str = "",
    ) -> dict[str, Any] | None:
        clean = " ".join(str(note).strip().split())
        if not clean:
            return None
        for existing in self.notes:
            if existing.get("note", "").lower() == clean.lower():
                return existing
        rec = {
            "id": f"exp_{len(self.notes) + 1:03d}",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "task": task,
            "source_attempt": source_attempt,
            "analyst_model": analyst_model,
            "failure_tags": list(failure_tags),
            "note": clean,
            "status": "candidate",
            "val_score_before": None,
            "val_score_after": None,
            "val_delta": None,
        }
        self.notes.append(rec)
        self.save()
        return rec

    def gate_candidates_on_val(
        self,
        *,
        task: str,
        val_before: float,
        val_after: float,
        winning_attempt: str | None = None,
        allowed_source_attempts: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Promote candidate notes to 'validated' ONLY when unseen val_seeds score improves
        AND the note actually contributed to (preceded/produced) the winning attempt."""
        delta = round(float(val_after) - float(val_before), 5)
        updated: list[dict[str, Any]] = []
        for rec in self.notes:
            if rec.get("task") == task and rec.get("status") == "candidate":
                src = str(rec.get("source_attempt") or "")
                in_lineage = (
                    allowed_source_attempts is None
                    or src in allowed_source_attempts
                    or (winning_attempt is not None and src == winning_attempt)
                )
                rec["val_score_before"] = round(float(val_before), 5)
                rec["val_score_after"] = round(float(val_after), 5)
                rec["val_delta"] = delta
                rec["status"] = "validated" if (delta > 0.0 and in_lineage) else "rejected"
                updated.append(rec)
        if updated:
            self.save()
        return updated

    def active_notes(
        self,
        *,
        task: str | None = None,
        include_candidates: bool = False,
        limit: int = 6,
    ) -> list[str]:
        allowed = {"validated", "candidate"} if include_candidates else {"validated"}
        selected = [
            rec
            for rec in self.notes
            if rec.get("status") in allowed and (task is None or rec.get("task") in (task, "all"))
        ]
        # Prefer validated notes with highest val_delta first
        selected.sort(
            key=lambda r: (
                1 if r.get("status") == "validated" else 0,
                float(r.get("val_delta") or 0.0),
            ),
            reverse=True,
        )
        return [str(r["note"]) for r in selected[:limit]]
