"""WP3 Phase A — isolated C2 observable diagnostic (NOT a competition skill).

Harness-only experiment:
  - Sweeps C2.position over a physically meaningful range
  - Measures permitted BM-Ceta image features
  - Logs evaluator-only c2Aperture for offline correlation (never for skill delivery)
  - Repeats reference poses for repeatability
  - Time-boxed (~10 min wall)

Does not modify shared factory / repair-prompt infrastructure.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from autotem.diagnostics import classify_failure_modes
from autotem.parallel import allocate_port_slots
from autotem.paths import REPO_ROOT, ensure_vendor_paths, get_git_sha
from autotem.twin_manager import TwinServer

TASK = "center_c2_aperture"
INTENSITIES = (0.35, 0.85)
FRAME_SIZE = 512
EXPOSURE_S = 0.04
MIN_SWEEP_SCALE_M = 2.0e-5  # 20 µm — avoid narrow inconclusive sweeps
MAX_WALL_S = 600.0


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_c2_xy(m: Any) -> np.ndarray:
    p = m.optics.aperture_mechanisms.C2.position
    return np.array([float(p.x), float(p.y)], dtype=np.float64)


def _set_c2_xy(m: Any, xy: np.ndarray) -> None:
    from autoscript_tem_microscope_client.structures import Point

    m.optics.aperture_mechanisms.C2.position = Point(float(xy[0]), float(xy[1]))


def _set_beam_shift(m: Any, xy: np.ndarray) -> None:
    from autoscript_tem_microscope_client.structures import Point

    m.optics.deflectors.beam_shift = Point(float(xy[0]), float(xy[1]))


def _acquire(m: Any) -> np.ndarray:
    from autoscript_tem_microscope_client.enumerations import CameraType

    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, FRAME_SIZE, EXPOSURE_S)
    return np.asarray(img.data, dtype=np.float64)


def _image_features(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
        return {
            "mean": float("nan"),
            "contrast": float("nan"),
            "saturated_frac": float("nan"),
            "illuminated_frac": float("nan"),
            "centroid_y": float("nan"),
            "centroid_x": float("nan"),
            "asymmetry": float("nan"),
        }
    finite = a[np.isfinite(a)]
    lo, hi = np.percentile(finite, [2.0, 99.9])
    contrast = float(hi - lo)
    mean = float(np.mean(finite))
    sat = float(np.mean(a >= (hi - 1e-12))) if hi > lo else 0.0
    thr = lo + 0.25 * max(contrast, 1e-12)
    mask = a >= thr
    illuminated = float(np.mean(mask))
    yy, xx = np.indices(a.shape)
    w = np.clip(a - lo, 0.0, None)
    wsum = float(np.sum(w))
    if wsum <= 1e-12:
        cy = cx = float("nan")
    else:
        cy = float(np.sum(yy * w) / wsum)
        cx = float(np.sum(xx * w) / wsum)
    # Asymmetry: distance between intensity centroid and binary mask centroid (px).
    if illuminated < 1e-6 or not np.isfinite(cx):
        asymmetry = float("nan")
    else:
        my = float(np.mean(yy[mask])) if np.any(mask) else float("nan")
        mx = float(np.mean(xx[mask])) if np.any(mask) else float("nan")
        asymmetry = float(math.hypot(cx - mx, cy - my)) if np.isfinite(mx) else float("nan")
    return {
        "mean": mean,
        "contrast": contrast,
        "saturated_frac": sat,
        "illuminated_frac": illuminated,
        "centroid_y": cy,
        "centroid_x": cx,
        "asymmetry": asymmetry,
    }


def _pair_features(f_lo: dict[str, float], f_hi: dict[str, float]) -> dict[str, float]:
    out = {}
    for k in ("mean", "contrast", "saturated_frac", "illuminated_frac", "asymmetry"):
        out[f"{k}_lo"] = f_lo[k]
        out[f"{k}_hi"] = f_hi[k]
        out[f"{k}_delta"] = (
            float(f_hi[k] - f_lo[k])
            if np.isfinite(f_lo[k]) and np.isfinite(f_hi[k])
            else float("nan")
        )
    if all(np.isfinite([f_lo["centroid_x"], f_lo["centroid_y"], f_hi["centroid_x"], f_hi["centroid_y"]])):
        out["wobble_px"] = float(
            math.hypot(f_hi["centroid_x"] - f_lo["centroid_x"], f_hi["centroid_y"] - f_lo["centroid_y"])
        )
        out["centroid_mid_x"] = 0.5 * (f_lo["centroid_x"] + f_hi["centroid_x"])
        out["centroid_mid_y"] = 0.5 * (f_lo["centroid_y"] + f_hi["centroid_y"])
    else:
        out["wobble_px"] = float("nan")
        out["centroid_mid_x"] = float("nan")
        out["centroid_mid_y"] = float("nan")
    return out


def _build_pose_grid(p0: np.ndarray) -> list[dict[str, Any]]:
    """Build a sweep spanning start → origin → beyond, plus an orthogonal cut."""
    r0 = float(np.linalg.norm(p0))
    scale = max(r0, MIN_SWEEP_SCALE_M)
    if r0 > 1e-12:
        radial = -p0 / r0  # toward API origin
    else:
        radial = np.array([1.0, 0.0], dtype=np.float64)
    perp = np.array([-radial[1], radial[0]], dtype=np.float64)

    poses: list[dict[str, Any]] = []
    seen: set[tuple[float, float]] = set()

    def _add(xy: np.ndarray, label: str, family: str, coord: float) -> None:
        key = (round(float(xy[0]), 12), round(float(xy[1]), 12))
        if key in seen:
            return
        seen.add(key)
        poses.append(
            {
                "label": label,
                "family": family,
                "coord": float(coord),
                "xy_m": [float(xy[0]), float(xy[1])],
            }
        )

    # Radial line: k=-2..+4 in units of `scale` along direction toward/through origin.
    # Guarantees coverage of start (near k=0), origin (k≈r0/scale ≤1), and beyond (≥2*scale).
    for k in (-2, -1, 0, 1, 2, 3, 4):
        xy = p0 + float(k) * scale * radial
        _add(xy, f"radial_k{k}", "radial", float(k) * scale)

    # Exact API origin
    _add(np.zeros(2), "api_origin", "radial", float(np.dot(-p0, radial)))

    # Orthogonal cut through origin
    for k in (-2, -1, 0, 1, 2):
        xy = float(k) * scale * perp
        _add(xy, f"ortho_k{k}", "orthogonal", float(k) * scale)

    return poses


def _measure_pose(
    m: Any,
    skills_mod: Any,
    xy: np.ndarray,
    *,
    intensities: tuple[float, float] = INTENSITIES,
) -> dict[str, Any]:
    _set_c2_xy(m, xy)
    # Brief settle readback
    readback = _read_c2_xy(m)
    c2 = float(skills_mod.metrics(m).get("c2Aperture"))
    feats = {}
    frames = {}
    for inten in intensities:
        m.optics.intensity = float(inten)
        arr = _acquire(m)
        frames[str(inten)] = arr
        feats[str(inten)] = _image_features(arr)
    pair = _pair_features(feats[str(intensities[0])], feats[str(intensities[1])])
    return {
        "commanded_xy_m": [float(xy[0]), float(xy[1])],
        "readback_xy_m": [float(readback[0]), float(readback[1])],
        "c2Aperture": c2,  # evaluator-only
        "features_by_intensity": feats,
        "pair_features": pair,
    }


def _spearman(xs: list[float], ys: list[float]) -> dict[str, Any]:
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(mask)) < 4:
        return {"rho": None, "pvalue": None, "n": int(np.count_nonzero(mask))}
    rho, p = stats.spearmanr(a[mask], b[mask])
    return {"rho": float(rho), "pvalue": float(p), "n": int(np.count_nonzero(mask))}


def _directional_score(coords: list[float], feat: list[float], err: list[float]) -> dict[str, Any]:
    """Fraction of adjacent steps where feature gradient agrees with moving toward lower error."""
    c = np.asarray(coords, dtype=np.float64)
    f = np.asarray(feat, dtype=np.float64)
    e = np.asarray(err, dtype=np.float64)
    order = np.argsort(c)
    c, f, e = c[order], f[order], e[order]
    agree = 0
    total = 0
    for i in range(len(c) - 1):
        df = f[i + 1] - f[i]
        de = e[i + 1] - e[i]
        if not (np.isfinite(df) and np.isfinite(de)) or abs(df) < 1e-12 or abs(de) < 1e-12:
            continue
        # Actionable if decreasing the feature (or increasing—take consistent sign vs error)
        # Score: sign(df) == sign(de) means feature tracks error (minimize feature ⇒ lower error)
        total += 1
        if np.sign(df) == np.sign(de):
            agree += 1
    frac = (agree / total) if total else None
    # Also test anti-correlated directional (maximize feature ⇒ lower error)
    agree_anti = total - agree if total else 0
    frac_anti = (agree_anti / total) if total else None
    best = None
    if frac is not None:
        if frac >= (frac_anti or 0):
            best = {"mode": "minimize_feature", "agreement": frac, "n_steps": total}
        else:
            best = {"mode": "maximize_feature", "agreement": frac_anti, "n_steps": total}
    return {
        "track_error_agreement": frac,
        "anti_track_agreement": frac_anti,
        "best": best,
        "actionable": bool(best and best["agreement"] is not None and best["agreement"] >= 0.7 and best["n_steps"] >= 3),
    }


def _analyze_seed(trials: list[dict[str, Any]]) -> dict[str, Any]:
    sweep = [t for t in trials if t.get("kind") == "sweep"]
    refs = [t for t in trials if t.get("kind") == "reference"]
    feature_keys = [
        "wobble_px",
        "mean_lo",
        "mean_hi",
        "contrast_lo",
        "contrast_hi",
        "saturated_frac_hi",
        "illuminated_frac_lo",
        "illuminated_frac_hi",
        "asymmetry_lo",
        "asymmetry_hi",
        "centroid_mid_x",
        "centroid_mid_y",
    ]
    errs = [float(t["measurement"]["c2Aperture"]) for t in sweep]
    # Displacement from API origin
    disp = [
        float(math.hypot(t["measurement"]["commanded_xy_m"][0], t["measurement"]["commanded_xy_m"][1]))
        for t in sweep
    ]

    per_feature: dict[str, Any] = {}
    for key in feature_keys:
        vals = [float(t["measurement"]["pair_features"].get(key, float("nan"))) for t in sweep]
        corr_err = _spearman(vals, errs)
        corr_disp = _spearman(vals, disp)
        # Directional on radial family only
        radial = [t for t in sweep if t.get("family") == "radial"]
        if len(radial) >= 4:
            dscore = _directional_score(
                [float(t["coord"]) for t in radial],
                [float(t["measurement"]["pair_features"].get(key, float("nan"))) for t in radial],
                [float(t["measurement"]["c2Aperture"]) for t in radial],
            )
        else:
            dscore = {"actionable": False, "best": None}
        per_feature[key] = {
            "corr_vs_c2Aperture": corr_err,
            "corr_vs_origin_distance": corr_disp,
            "directional": dscore,
        }

    # Repeatability at reference pose
    ref_errs = [float(t["measurement"]["c2Aperture"]) for t in refs]
    ref_wobble = [float(t["measurement"]["pair_features"].get("wobble_px", float("nan"))) for t in refs]
    repeatability = {
        "n_ref": len(refs),
        "c2Aperture_std": float(np.nanstd(ref_errs)) if refs else None,
        "c2Aperture_range": float(np.nanmax(ref_errs) - np.nanmin(ref_errs)) if refs else None,
        "wobble_px_std": float(np.nanstd(ref_wobble)) if refs else None,
        "wobble_px_range": float(np.nanmax(ref_wobble) - np.nanmin(ref_wobble)) if refs else None,
    }

    # Hypotheses for this seed
    origin_trials = [t for t in sweep if t.get("label") == "api_origin"]
    start_trials = [t for t in sweep if t.get("label") == "radial_k0"]
    h1 = {
        "claim": "API (0,0) is not the c2Aperture minimum on the swept range",
        "supported": None,
        "detail": {},
    }
    if sweep:
        best = min(sweep, key=lambda t: float(t["measurement"]["c2Aperture"]))
        origin_err = float(origin_trials[0]["measurement"]["c2Aperture"]) if origin_trials else None
        h1["detail"] = {
            "best_label": best["label"],
            "best_c2Aperture": float(best["measurement"]["c2Aperture"]),
            "origin_c2Aperture": origin_err,
        }
        if origin_err is not None:
            h1["supported"] = bool(float(best["measurement"]["c2Aperture"]) + 1e-6 < origin_err)

    h2 = {
        "claim": "Intensity-pair wobble minimum ≠ grader minimum on swept range",
        "supported": None,
        "detail": {},
    }
    wobble_ok = [t for t in sweep if np.isfinite(t["measurement"]["pair_features"].get("wobble_px", float("nan")))]
    if wobble_ok:
        best_w = min(wobble_ok, key=lambda t: float(t["measurement"]["pair_features"]["wobble_px"]))
        best_e = min(sweep, key=lambda t: float(t["measurement"]["c2Aperture"]))
        h2["detail"] = {
            "wobble_min_label": best_w["label"],
            "wobble_min_px": float(best_w["measurement"]["pair_features"]["wobble_px"]),
            "wobble_min_c2Aperture": float(best_w["measurement"]["c2Aperture"]),
            "error_min_label": best_e["label"],
            "error_min_c2Aperture": float(best_e["measurement"]["c2Aperture"]),
        }
        h2["supported"] = best_w["label"] != best_e["label"]

    actionable = [
        k
        for k, v in per_feature.items()
        if (v.get("directional") or {}).get("actionable")
    ]
    correlative = [
        k
        for k, v in per_feature.items()
        if (v.get("corr_vs_c2Aperture") or {}).get("rho") is not None
        and abs(float(v["corr_vs_c2Aperture"]["rho"])) >= 0.5
        and float(v["corr_vs_c2Aperture"].get("pvalue") or 1.0) < 0.1
    ]
    h3 = {
        "claim": "At least one permitted feature correlates with c2Aperture on this seed's sweep",
        "supported": bool(correlative),
        "correlative_features": correlative,
        "actionable_directional_features": actionable,
    }

    return {
        "n_sweep": len(sweep),
        "n_reference": len(refs),
        "c2Aperture_min": float(np.min(errs)) if errs else None,
        "c2Aperture_max": float(np.max(errs)) if errs else None,
        "c2Aperture_at_start": float(start_trials[0]["measurement"]["c2Aperture"]) if start_trials else None,
        "c2Aperture_at_origin": float(origin_trials[0]["measurement"]["c2Aperture"]) if origin_trials else None,
        "repeatability": repeatability,
        "per_feature": per_feature,
        "hypotheses": {"H1": h1, "H2": h2, "H3": h3},
    }


def _plot_seed(out_dir: Path, seed: int, trials: list[dict[str, Any]]) -> list[str]:
    sweep = [t for t in trials if t.get("kind") == "sweep" and t.get("family") == "radial"]
    if not sweep:
        return []
    sweep = sorted(sweep, key=lambda t: float(t["coord"]))
    coords = [float(t["coord"]) * 1e6 for t in sweep]  # µm along radial axis
    err = [float(t["measurement"]["c2Aperture"]) for t in sweep]
    paths = []

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(coords, err, "o-", color="#1f4e79")
    ax.set_xlabel("Radial coordinate along start→origin axis (µm, relative)")
    ax.set_ylabel("Evaluator-only c2Aperture (sim units)")
    ax.set_title(f"Seed {seed}: aperture error vs radial C2 sweep")
    ax.grid(True, alpha=0.3)
    p = out_dir / f"seed{seed}_c2Aperture_vs_radial.png"
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    for key, ylabel in (
        ("wobble_px", "Intensity-pair centroid wobble (px)"),
        ("illuminated_frac_hi", "Illuminated fraction (high intensity)"),
        ("contrast_hi", "Contrast (high intensity)"),
        ("asymmetry_hi", "Centroid vs mask asymmetry (px)"),
    ):
        vals = [float(t["measurement"]["pair_features"].get(key, float("nan"))) for t in sweep]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(coords, vals, "s-", color="#8b4513", label=key)
        ax.set_xlabel("Radial coordinate (µm, relative)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Seed {seed}: {key} vs radial C2 sweep")
        ax.grid(True, alpha=0.3)
        p = out_dir / f"seed{seed}_{key}_vs_radial.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(str(p))

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.scatter(err, vals, c=coords, cmap="viridis", s=40)
        ax.set_xlabel("Evaluator-only c2Aperture")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Seed {seed}: {key} vs c2Aperture (color=radial µm)")
        ax.grid(True, alpha=0.3)
        p = out_dir / f"seed{seed}_{key}_vs_c2Aperture.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(str(p))

    return paths


def _retag_prior(out_dir: Path) -> dict[str, Any]:
    paths = {
        "baseline": REPO_ROOT
        / "results/baselines/oneshot_codex_gpt63astra_dev6/eval.json",
        "r1_smoke": REPO_ROOT
        / "results/factory/c2_repair_from_baseline_20261215T205154Z/center_c2_aperture/center_c2_aperture_r1.smoke.json",
        "r2_smoke": REPO_ROOT
        / "results/factory/c2_repair_from_baseline_20261215T205154Z/center_c2_aperture/center_c2_aperture_r2.smoke.json",
        "r3_smoke": REPO_ROOT
        / "results/factory/c2_repair_from_baseline_20261215T205154Z/center_c2_aperture/center_c2_aperture_r3.smoke.json",
    }
    tagged: dict[str, Any] = {}
    for name, path in paths.items():
        if not path.exists():
            tagged[name] = {"error": f"missing {path}"}
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if name == "baseline":
            runs = list((doc.get("tasks") or {}).get(TASK, {}).get("runs") or [])
        else:
            runs = list((doc.get("tasks") or {}).get(TASK, {}).get("runs") or [])
        rows = []
        for r in runs:
            tags = classify_failure_modes(TASK, r)
            rows.append(
                {
                    "seed": r.get("seed"),
                    "ok": r.get("ok"),
                    "check_details": r.get("check_details"),
                    "n_images": (r.get("trace_summary") or {}).get("n_images"),
                    "failure_tags": tags,
                }
            )
        tagged[name] = rows
    (out_dir / "prior_failure_tags.json").write_text(
        json.dumps(tagged, indent=2, default=float) + "\n", encoding="utf-8"
    )
    return tagged


def _write_skill_safe_guidance(
    out_dir: Path,
    per_seed: dict[str, Any],
    cross: dict[str, Any],
    tagged: dict[str, Any],
) -> None:
    """Guidance for a future repair LLM — no privileged coords / lookup tables."""
    lines = [
        "# Skill-safe experimental guidance for center_c2_aperture (WP3 Phase A)",
        "",
        "Scope: preliminary evidence from smoke seeds [1, 2] only — not proof of generalizability.",
        "",
        "## Empirically rejected premises (do not repeat)",
        "- Setting `C2.position` once to API `(0, 0)` and trusting readback/`reliable`.",
        "- Calling `C2.reset_positions()` as a centering strategy.",
        "- Assuming vendor `RunApertureCentering` / self-reported Good equals grader success.",
        "",
        "## Prior campaign failure tags (offline)",
    ]
    for name, rows in tagged.items():
        if isinstance(rows, dict) and rows.get("error"):
            lines.append(f"- {name}: {rows['error']}")
            continue
        tag_counts: dict[str, int] = {}
        for r in rows:
            for t in r.get("failure_tags") or []:
                tag_counts[t] = tag_counts.get(t, 0) + 1
        lines.append(f"- {name}: {tag_counts}")

    lines.extend(
        [
            "",
            "## Observable classes (permitted camera features only)",
            "Distinguish:",
            "- Correlative: tracks evaluator residual statistically on the sweep.",
            "- Directional/actionable: local feature gradient along a 1D actuation axis",
            "  consistently points toward lower residual (closed-loop usable).",
            "",
            "### Per-seed actionable directional features",
        ]
    )
    for seed, an in per_seed.items():
        h3 = an["hypotheses"]["H3"]
        lines.append(
            f"- seed {seed}: actionable={h3.get('actionable_directional_features')}; "
            f"correlative={h3.get('correlative_features')}"
        )
    lines.extend(
        [
            "",
            "### Cross-seed preliminary consensus",
            f"- Features correlative on both seeds: {cross.get('correlative_both')}",
            f"- Features actionable on both seeds: {cross.get('actionable_both')}",
            f"- Features correlative on any seed: {cross.get('correlative_any')}",
            f"- Features actionable on any seed: {cross.get('actionable_any')}",
            "",
            "## Repair constraints (skill-safe)",
            "- Use only public AutoScript + camera observables; never `twin.*` / `.service` / grader scalars.",
            "- Closed-loop must **actuate** `optics.aperture_mechanisms.C2.position` using an image-derived",
            "  objective that showed directional feedback in diagnostics when available.",
            "- If no feature was directional on both seeds, treat objectives as provisional and verify",
            "  across intensity; do not hardcode seed-specific positions or lookup tables.",
            "- Do not transfer evaluator-only numeric targets into the skill.",
            "",
            f"Generated {_now()} git={get_git_sha(REPO_ROOT)}",
        ]
    )
    (out_dir / "skill_safe_guidance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_seed(
    m: Any,
    skills_mod: Any,
    seed: int,
    deadline: float,
) -> dict[str, Any]:
    params, truth = skills_mod.prepare(m, TASK, seed)
    del params, truth
    p0 = _read_c2_xy(m)
    _set_beam_shift(m, np.zeros(2))
    original_intensity = float(m.optics.intensity)

    poses = _build_pose_grid(p0)
    trials: list[dict[str, Any]] = []

    def _budget_ok() -> bool:
        return time.perf_counter() < deadline

    # Reference repeats at start pose (begin)
    for rep in range(3):
        if not _budget_ok():
            break
        meas = _measure_pose(m, skills_mod, p0)
        trials.append(
            {
                "kind": "reference",
                "phase": "begin",
                "rep": rep,
                "label": "start_ref",
                "family": "reference",
                "coord": 0.0,
                "measurement": meas,
                "timestamp_utc": _now(),
            }
        )

    # Main sweep
    for pose in poses:
        if not _budget_ok():
            break
        xy = np.asarray(pose["xy_m"], dtype=np.float64)
        meas = _measure_pose(m, skills_mod, xy)
        trials.append(
            {
                "kind": "sweep",
                "label": pose["label"],
                "family": pose["family"],
                "coord": pose["coord"],
                "measurement": meas,
                "timestamp_utc": _now(),
            }
        )

    # Mid reference
    if _budget_ok():
        meas = _measure_pose(m, skills_mod, p0)
        trials.append(
            {
                "kind": "reference",
                "phase": "mid",
                "rep": 0,
                "label": "start_ref",
                "family": "reference",
                "coord": 0.0,
                "measurement": meas,
                "timestamp_utc": _now(),
            }
        )

    # Beam-shift confounder at fixed start C2
    confounder = []
    scale = max(float(np.linalg.norm(p0)), MIN_SWEEP_SCALE_M)
    for k, shift in enumerate([0.0, 0.5 * scale, 1.0 * scale]):
        if not _budget_ok():
            break
        _set_c2_xy(m, p0)
        _set_beam_shift(m, np.array([shift, 0.0]))
        meas = _measure_pose(m, skills_mod, p0)
        row = {
            "beam_shift_x_m": float(shift),
            "measurement": meas,
            "timestamp_utc": _now(),
        }
        confounder.append(row)
        trials.append(
            {
                "kind": "beam_shift_confounder",
                "label": f"beam_shift_k{k}",
                "family": "beam_shift",
                "coord": float(shift),
                "measurement": meas,
                "timestamp_utc": _now(),
            }
        )
    _set_beam_shift(m, np.zeros(2))

    # End references
    for rep in range(3):
        if not _budget_ok():
            break
        meas = _measure_pose(m, skills_mod, p0)
        trials.append(
            {
                "kind": "reference",
                "phase": "end",
                "rep": rep,
                "label": "start_ref",
                "family": "reference",
                "coord": 0.0,
                "measurement": meas,
                "timestamp_utc": _now(),
            }
        )

    # Restore
    _set_c2_xy(m, p0)
    _set_beam_shift(m, np.zeros(2))
    m.optics.intensity = original_intensity

    # H4 from confounder
    h4 = {
        "claim": "beam_shift changes image centroids/wobble without fixing c2Aperture",
        "supported": None,
        "detail": {},
    }
    if len(confounder) >= 2:
        errs = [float(c["measurement"]["c2Aperture"]) for c in confounder]
        wobs = [float(c["measurement"]["pair_features"].get("wobble_px", float("nan"))) for c in confounder]
        h4["detail"] = {
            "c2Aperture_range": float(np.nanmax(errs) - np.nanmin(errs)),
            "wobble_px_range": float(np.nanmax(wobs) - np.nanmin(wobs)) if np.any(np.isfinite(wobs)) else None,
        }
        h4["supported"] = bool(
            h4["detail"]["c2Aperture_range"] < 0.02
            and h4["detail"]["wobble_px_range"] is not None
            and h4["detail"]["wobble_px_range"] > 5.0
        )

    analysis = _analyze_seed(trials)
    analysis["hypotheses"]["H4"] = h4
    analysis["start_xy_m"] = [float(p0[0]), float(p0[1])]
    analysis["sweep_scale_m"] = max(float(np.linalg.norm(p0)), MIN_SWEEP_SCALE_M)
    analysis["n_poses_planned"] = len(poses)
    analysis["budget_exhausted"] = not _budget_ok()

    return {
        "seed": seed,
        "trials": trials,
        "confounder": confounder,
        "analysis": analysis,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="WP3 Phase A C2 observable diagnostic")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--max-wall-s", type=float, default=MAX_WALL_S)
    args = ap.parse_args()

    ensure_vendor_paths()
    from mlm3 import skills as skills_mod

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = REPO_ROOT / "results" / "diagnostics" / f"c2_observable_sweep_{ts}"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tagged = _retag_prior(out_dir)

    t0 = time.perf_counter()
    deadline = t0 + float(args.max_wall_s)
    slot = allocate_port_slots(1, need_workbench=(args.engine == "chrome"))[0]

    seed_results: list[dict[str, Any]] = []
    plot_paths: list[str] = []

    meta = {
        "run_name": out_dir.name,
        "started_utc": _now(),
        "git_sha": get_git_sha(REPO_ROOT),
        "engine": args.engine,
        "seeds": list(args.seeds),
        "max_wall_s": args.max_wall_s,
        "min_sweep_scale_m": MIN_SWEEP_SCALE_M,
        "intensities": list(INTENSITIES),
        "frame_size": FRAME_SIZE,
        "exposure_s": EXPOSURE_S,
        "note": "Evaluator-only c2Aperture retained in harness receipts only.",
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    with TwinServer(
        engine=args.engine,
        port=slot.port,
        link_port=slot.link_port,
        workbench_port=slot.workbench_port,
        lean=True,
        wave_cache=True,
        log_dir=out_dir / "twin_logs",
    ) as twin:
        del twin
        m = skills_mod.connect(slot.port)
        for seed in args.seeds:
            if time.perf_counter() >= deadline:
                print(f"[WP3] wall budget exhausted before seed {seed}", flush=True)
                break
            print(f"[WP3] seed {seed} begin remaining={deadline - time.perf_counter():.1f}s", flush=True)
            result = run_seed(m, skills_mod, seed, deadline)
            seed_results.append(result)
            plot_paths.extend(_plot_seed(fig_dir, seed, result["trials"]))
            print(
                f"[WP3] seed {seed} done n_trials={len(result['trials'])} "
                f"c2_range=[{result['analysis'].get('c2Aperture_min')}, {result['analysis'].get('c2Aperture_max')}]",
                flush=True,
            )

    # Cross-seed summary
    per_seed_an = {str(r["seed"]): r["analysis"] for r in seed_results}
    actionable_maps = {
        s: set(an["hypotheses"]["H3"].get("actionable_directional_features") or [])
        for s, an in per_seed_an.items()
    }
    correlative_maps = {
        s: set(an["hypotheses"]["H3"].get("correlative_features") or [])
        for s, an in per_seed_an.items()
    }
    seeds_l = list(per_seed_an.keys())
    if len(seeds_l) >= 2:
        a0, a1 = actionable_maps[seeds_l[0]], actionable_maps[seeds_l[1]]
        c0, c1 = correlative_maps[seeds_l[0]], correlative_maps[seeds_l[1]]
        cross = {
            "actionable_both": sorted(a0 & a1),
            "actionable_any": sorted(a0 | a1),
            "correlative_both": sorted(c0 & c1),
            "correlative_any": sorted(c0 | c1),
            "caveat": "Two smoke seeds only — preliminary, not generalizable proof.",
        }
    else:
        cross = {
            "actionable_both": [],
            "actionable_any": sorted(actionable_maps.get(seeds_l[0], set())) if seeds_l else [],
            "correlative_both": [],
            "correlative_any": sorted(correlative_maps.get(seeds_l[0], set())) if seeds_l else [],
            "caveat": "Fewer than 2 seeds completed within wall budget.",
        }

    # Aggregate hypothesis board
    hyp_board = {}
    for hid in ("H1", "H2", "H3", "H4"):
        supports = []
        for s, an in per_seed_an.items():
            supports.append({"seed": s, "supported": (an.get("hypotheses") or {}).get(hid, {}).get("supported")})
        hyp_board[hid] = {
            "per_seed": supports,
            "preliminary_consensus": (
                "supported"
                if supports and all(x["supported"] is True for x in supports)
                else (
                    "rejected"
                    if supports and all(x["supported"] is False for x in supports)
                    else "mixed_or_inconclusive"
                )
            ),
        }

    wall_s = time.perf_counter() - t0
    summary = {
        "wall_seconds": round(wall_s, 3),
        "completed_seeds": [r["seed"] for r in seed_results],
        "hypothesis_board": hyp_board,
        "cross_seed": cross,
        "per_seed_analysis": per_seed_an,
        "figures": plot_paths,
        "ended_utc": _now(),
    }

    # Strip large arrays already not stored; write raw trials compactly
    raw = []
    for r in seed_results:
        raw.append(
            {
                "seed": r["seed"],
                "analysis": r["analysis"],
                "trials": r["trials"],
                "confounder": r["confounder"],
            }
        )

    (out_dir / "raw_trials.json").write_text(json.dumps(raw, indent=2, default=float) + "\n", encoding="utf-8")
    (out_dir / "correlation_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )
    _write_skill_safe_guidance(out_dir, per_seed_an, cross, tagged)

    # Human markdown report
    md = [
        f"# C2 observable sweep `{out_dir.name}`",
        "",
        f"- Wall: **{wall_s:.1f}s** / budget {args.max_wall_s:.0f}s",
        f"- Engine: `{args.engine}` · seeds {summary['completed_seeds']} · git `{meta['git_sha']}`",
        f"- Min sweep scale: {MIN_SWEEP_SCALE_M:.1e} m",
        "- Caveat: smoke seeds only — preliminary evidence.",
        "",
        "## Hypothesis board",
    ]
    for hid, board in hyp_board.items():
        md.append(f"- **{hid}** ({board['preliminary_consensus']}): {board['per_seed']}")
    md.extend(["", "## Cross-seed feature consensus", "```json", json.dumps(cross, indent=2), "```", ""])
    for s, an in per_seed_an.items():
        md.append(f"## Seed {s}")
        md.append(
            f"- c2Aperture range [{an.get('c2Aperture_min')}, {an.get('c2Aperture_max')}] "
            f"start={an.get('c2Aperture_at_start')} origin={an.get('c2Aperture_at_origin')}"
        )
        md.append(f"- repeatability: {an.get('repeatability')}")
        md.append(f"- H1–H4: {an.get('hypotheses')}")
        md.append("")
    md.append("## Figures")
    for p in plot_paths:
        md.append(f"- `{Path(p).name}`")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[WP3] DONE wall={wall_s:.1f}s out={out_dir}", flush=True)
    print(json.dumps({"hypothesis_board": hyp_board, "cross_seed": cross}, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
