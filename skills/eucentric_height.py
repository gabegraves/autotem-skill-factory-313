"""Fast, self-calibrating TEM eucentric height alignment via analytic alpha-tilt parallax."""

import math

import numpy as np
from numpy.linalg import norm
from scipy import fft, ndimage

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "eucentric_height",
    "task": "eucentric_height",
    "instrument": "TEM",
    "description": (
        "Self-calibrating alpha-tilt parallax eucentric height alignment using "
        "readback-compensated tilt pairs, a single Z-probe slope calibration, "
        "and high-sensitivity fine tilt polish."
    ),
    "parameters": {},
}

_SAT_LIMIT = 239000.0
_TARGET_P90 = 85000.0
_FRAME_SIZE = 512
_Z_LIMIT_UM = 360.0


class _MeasurementError(Exception):
    """Raised when an image or registration cannot be trusted."""


def _acquire(m, exposure, log):
    """Acquire a 512x512 BM-Ceta frame and compute its illuminated interior mask."""
    img = m.acquisition.acquire_camera_image(
        CameraType.BM_CETA, _FRAME_SIZE, float(exposure)
    )
    log["frames"] += 1
    px_um = float(img.metadata.binary_result.pixel_size.x) * 1e6
    data = np.asarray(img.data, dtype=np.float32)

    if not (0.0 < px_um < math.inf and np.isfinite(data).all()):
        raise _MeasurementError("invalid frame or pixel size")

    sat = data >= _SAT_LIMIT
    sat_frac = float(sat.mean())
    smooth = ndimage.uniform_filter(data, size=7)
    p10, p90, p995 = np.percentile(smooth[::2, ::2], [10.0, 90.0, 99.5])

    # Fast path when the spread beam uniformly overfills the camera without saturation.
    if sat_frac < 0.001 and p90 > 20.0 and p10 > 0.35 * p90:
        mask = np.ones(data.shape, dtype=bool)
        mask[:12, :] = False
        mask[-12:, :] = False
        mask[:, :12] = False
        mask[:, -12:] = False
        cov = 1.0
    else:
        thresh = max(10.0, 0.45 * p90, 0.25 * p995)
        lit = (smooth > thresh) & ~sat
        mask = ndimage.minimum_filter(lit, size=21, mode="constant", cval=0)
        cov = float(mask.mean())

    return data, mask, {
        "px_um": px_um,
        "cov": cov,
        "p90": float(p90),
        "sat_frac": sat_frac,
    }


def _prepare_pair(raw_a, mask_a, raw_b, mask_b):
    """Flatten illumination and apply a shared smooth interior mask to both frames."""
    common = mask_a & mask_b
    cov = float(common.mean())
    if cov < 0.30:
        raise _MeasurementError(f"insufficient common illumination ({cov:.2f})")

    taper = ndimage.uniform_filter(common.astype(np.float32), size=11) * common
    out = []
    for raw in (raw_a, raw_b):
        bg = ndimage.uniform_filter(raw, size=19)
        detail = raw / np.maximum(bg, 1.0) - 1.0
        vals = detail[common]
        std = float(vals.std())
        if not math.isfinite(std) or std < 1e-7:
            raise _MeasurementError("flat specimen contrast")
        normed = np.clip((detail - float(vals.mean())) / std, -6.0, 6.0)
        out.append((normed * taper).astype(np.float32, copy=False))
    return out[0], out[1], cov


def _shift_px(a, b, min_score=6.5):
    """Measure (drow, dcol) shift in pixels moving content of `a` onto `b`."""
    h, w = a.shape
    radius = int(0.46 * min(h, w))
    size = (fft.next_fast_len(2 * h), fft.next_fast_len(2 * w))

    best_score = -1.0
    for use_bandpass in (False, True):
        fa, fb = a, b
        if use_bandpass:
            fa = ndimage.gaussian_filter(a, 1.6) - ndimage.uniform_filter(a, size=21)
            fb = ndimage.gaussian_filter(b, 1.6) - ndimage.uniform_filter(b, size=21)

        cross = fft.rfft2(fb, s=size) * fft.rfft2(fa, s=size).conj()
        power = np.abs(cross)
        cross /= np.sqrt(power + 0.15 * float(power.mean()) + 1e-12)
        corr = fft.irfft2(cross, s=size)

        idx = np.arange(-radius, radius + 1)
        region = corr[np.ix_(idx, idx)]
        i, j = np.unravel_index(int(np.argmax(region)), region.shape)
        peak = float(region[i, j])
        mean = float(region.mean())
        std = max(float(region.std()), 1e-12)
        score = (peak - mean) / std
        best_score = max(best_score, score)

        if not math.isfinite(score) or score < min_score:
            continue
        if min(i, j, 2 * radius - i, 2 * radius - j) < 2:
            continue

        masked = region.copy()
        masked[max(0, i - 6):i + 7, max(0, j - 6):j + 7] = -np.inf
        if float(masked.max()) > 0.90 * peak:
            continue

        delta = np.array([float(i - radius), float(j - radius)], dtype=np.float64)
        for axis, line, p in ((0, region[:, j], i), (1, region[i, :], j)):
            left = float(line[p - 1])
            right = float(line[p + 1])
            curv = 2.0 * peak - left - right
            if curv > 1e-12:
                delta[axis] += float(np.clip(0.5 * (right - left) / curv, -0.5, 0.5))

        return delta, score

    raise _MeasurementError(f"weak registration (best score={best_score:.2f})")


def _select_mag(mag_ctrl, available_mags, target_nominal):
    selected = min(
        available_mags,
        key=lambda v: abs(math.log(float(v.nominal) / target_nominal)),
    )
    mag_ctrl.value = selected
    return float(selected.nominal)


def _setup_beam_and_grab(m, optics, state, log):
    """Acquire a frame, adapting intensity/exposure only if clipped, dim, or saturated."""
    for _ in range(5):
        data, mask, st = _acquire(m, state["exposure"], log)
        state["px_um"] = st["px_um"]
        state["fov_um"] = _FRAME_SIZE * st["px_um"]

        if st["sat_frac"] >= 0.002:
            if st["p90"] > 20.0 and state["exposure"] > 0.005:
                state["exposure"] = max(0.002, state["exposure"] * 0.25)
                log["adjustments"].append(f"reduce_exp={state['exposure']:.4f}")
                continue
            state["intensity"] = min(0.99, state["intensity"] + 0.08)
            optics.intensity = state["intensity"]
            log["adjustments"].append(f"widen_sat_int={state['intensity']:.3f}")
            continue

        if st["cov"] < 0.48:
            if state["intensity"] < 0.97:
                state["intensity"] = min(0.98, state["intensity"] + 0.12)
                optics.intensity = state["intensity"]
                log["adjustments"].append(f"widen_cov_int={state['intensity']:.3f}")
                continue
            if state["intensity"] > 0.5:
                state["intensity"] = 0.08
                optics.intensity = state["intensity"]
                log["adjustments"].append("flip_low_int=0.08")
                continue

        if st["p90"] < 300.0 and state["exposure"] < 6.0:
            scale = _TARGET_P90 / max(st["p90"], 5.0)
            state["exposure"] = float(np.clip(state["exposure"] * scale, 0.1, 9.5))
            log["adjustments"].append(f"boost_exp={state['exposure']:.3f}")
            continue

        # Zero-cost dose adjustment for subsequent frames without retaking the current frame.
        if st["p90"] > 300.0 and not state["exp_tuned"]:
            state["exposure"] = float(
                np.clip(state["exposure"] * (_TARGET_P90 / st["p90"]), 0.002, 9.5)
            )
            state["exp_tuned"] = True

        return data, mask, st

    return data, mask, st


def _tilt_pair(
    m,
    stage,
    optics,
    state,
    a_start_rad,
    a_end_rad,
    cur_z_um,
    log,
    a1_known=None,
    min_score=6.5,
):
    """Measure normalized parallax vector p = delta_um / (sin(a2) - sin(a1)) in um."""
    if a1_known is None:
        stage.absolute_move(StagePosition(a=float(a_start_rad)))
        pos1 = stage.position
        a1 = float(pos1.a)
        cur_z_um = float(pos1.z) * 1e6
    else:
        a1 = float(a1_known)

    raw1, mask1, st1 = _setup_beam_and_grab(m, optics, state, log)

    stage.absolute_move(StagePosition(a=float(a_end_rad)))
    a2 = float(stage.position.a)
    raw2, mask2, st2 = _acquire(m, state["exposure"], log)

    dsin = math.sin(a2) - math.sin(a1)
    if abs(dsin) < 1e-4:
        raise _MeasurementError("tilt delta too small")

    f1, f2, _ = _prepare_pair(raw1, mask1, raw2, mask2)
    delta_px, score = _shift_px(f1, f2, min_score=min_score)
    px_um = 0.5 * (st1["px_um"] + st2["px_um"])
    parallax_um = (delta_px * px_um) / dsin

    log["pairs"].append({
        "mag": state["mag"],
        "a1_deg": round(math.degrees(a1), 4),
        "a2_deg": round(math.degrees(a2), 4),
        "z_um": round(cur_z_um, 4),
        "shift_px": [round(float(x), 3) for x in delta_px],
        "parallax_um": [round(float(x), 4) for x in parallax_um],
        "parallax_norm_um": round(float(norm(parallax_um)), 4),
        "score": round(float(score), 2),
        "p90": round(float(st1["p90"]), 1),
    })
    return parallax_um, score, a2, cur_z_um


def run(microscope, **params) -> dict:
    m = microscope
    stage = m.specimen.stage
    optics = m.optics
    mag_ctrl = optics.magnification
    lens = optics.focusing.tem

    # Switch to fast mid-mag first so subsequent getters avoid slow high-mag frame waits.
    old_mag = mag_ctrl.value
    available_mags = [v for v in mag_ctrl.available_values if v.nominal > 0]
    work_mag = _select_mag(mag_ctrl, available_mags, 21500.0)

    old_intensity = float(optics.intensity)
    old_focus = float(lens.focus)
    focus_modified = False
    at_zero_a = False
    z0_um = None
    final_z_m = None

    log = {
        "frames": 0,
        "adjustments": [],
        "pairs": [],
        "z_moves_um": [],
        "retries": [],
    }

    reliable = False
    try:
        state = {
            "mag": work_mag,
            "intensity": 0.78,
            "exposure": 4.5,
            "exp_tuned": False,
            "px_um": 0.0055,
            "fov_um": 2.8,
        }
        optics.intensity = state["intensity"]

        # --- Pair 1: Coarse tilt at starting Z ---
        # +-0.45 deg at 21.5 kx (FOV 2.8 um) handles up to +-80 um in one shot
        # (both +-45 um isolated and +-90 um sequential carryover) with >55% overlap.
        p1 = None
        a_coarse = math.radians(0.45)

        for target_mag, deg, add_defocus in (
            (21500.0, 0.45, False),
            (21500.0, 0.25, False),
            (21500.0, 0.45, True),
            (11000.0, 0.75, True),
        ):
            if abs(state["mag"] - target_mag) / target_mag > 0.12:
                state["mag"] = _select_mag(mag_ctrl, available_mags, target_mag)
                state["intensity"] = 0.88
                state["exp_tuned"] = False
                optics.intensity = state["intensity"]
            if add_defocus and not focus_modified:
                lens.focus = -0.15
                focus_modified = True
            a_coarse = math.radians(deg)
            try:
                p1, _, _, z0_um = _tilt_pair(
                    m, stage, optics, state, -a_coarse, a_coarse, 0.0, log
                )
                break
            except _MeasurementError as exc:
                log["retries"].append(f"pair1@{target_mag:.0f}/{deg}: {exc}")

        if p1 is None or z0_um is None:
            raise _MeasurementError("coarse pair 1 failed at all magnifications")

        est0 = float(norm(p1))

        # --- Single Z Probe + Pair 2 (reuses current +a_coarse tilt when safe!) ---
        probe_um = float(np.clip(0.32 * est0, 6.0, 14.0))
        slope = None
        gain = None
        axis = None
        z1_um = z0_um
        p2 = p1

        for probe_sign, a_scale in ((1.0, 1.0), (-1.0, 0.6)):
            z1_target_um = float(
                np.clip(z0_um + probe_sign * probe_um, -_Z_LIMIT_UM, _Z_LIMIT_UM)
            )
            max_possible = est0 + abs(z1_target_um - z0_um)
            max_safe_a = math.asin(
                min(1.0, 0.21 * state["fov_um"] / max(max_possible, 1.0))
            )
            a_try = a_coarse * a_scale

            try:
                if probe_sign > 0 and max_safe_a >= a_try * 0.95:
                    stage.absolute_move(StagePosition(z=z1_target_um * 1e-6))
                    pos = stage.position
                    z1_um, a1_p2 = float(pos.z) * 1e6, float(pos.a)
                    dz_probe = z1_um - z0_um
                    log["z_moves_um"].append(round(dz_probe, 4))
                    p2, _, _, _ = _tilt_pair(
                        m, stage, optics, state, a_try, -a_try, z1_um, log, a1_known=a1_p2
                    )
                else:
                    a_p2 = max(math.radians(0.20), min(a_try, max_safe_a))
                    stage.absolute_move(
                        StagePosition(z=z1_target_um * 1e-6, a=float(a_p2))
                    )
                    pos = stage.position
                    z1_um, a1_p2 = float(pos.z) * 1e6, float(pos.a)
                    dz_probe = z1_um - z0_um
                    log["z_moves_um"].append(round(dz_probe, 4))
                    p2, _, _, _ = _tilt_pair(
                        m, stage, optics, state, a_p2, -a_p2, z1_um, log, a1_known=a1_p2
                    )

                if abs(dz_probe) < 1.0:
                    raise _MeasurementError("Z probe did not move")

                cand_slope = (p2 - p1) / dz_probe
                cand_gain = float(norm(cand_slope))
                if not (0.5 <= cand_gain <= 1.6):
                    raise _MeasurementError(f"unphysical Z gain ({cand_gain:.3f})")

                cand_axis = cand_slope / cand_gain
                trans1 = float(norm(p1 - cand_axis * float(np.dot(p1, cand_axis))) / cand_gain)
                if trans1 > max(2.0, 0.18 * est0):
                    raise _MeasurementError(f"non-collinear probe (trans={trans1:.2f} um)")

                slope, gain, axis = cand_slope, cand_gain, cand_axis
                break
            except _MeasurementError as exc:
                log["retries"].append(f"pair2({probe_sign:+.0f}): {exc}")

        if slope is None or gain is None or axis is None:
            raise _MeasurementError("Z slope calibration failed")

        log["gain"] = round(gain, 4)
        log["axis"] = [round(float(x), 4) for x in axis]

        # --- Combined Jump 1 to eucentric Z + tilt to -a_fine + fixed underfocus ---
        # A fixed -4.5 um objective offset keeps Fresnel phase contrast strong at Z = 0
        # without biasing mechanical alpha-tilt parallax.
        err1_um = float(np.dot(p2, axis) / gain)
        step1_um = float(np.clip(-err1_um, -120.0, 120.0))
        z2_target_um = float(np.clip(z1_um + step1_um, -_Z_LIMIT_UM, _Z_LIMIT_UM))
        uncertainty = max(1.0, 0.08 * abs(step1_um))
        a_fine = max(
            math.radians(2.5),
            min(
                math.radians(8.0),
                math.asin(min(1.0, 0.18 * state["fov_um"] / max(uncertainty, 0.5))),
            ),
        )

        if not focus_modified:
            lens.focus = -0.15
            focus_modified = True

        stage.absolute_move(StagePosition(z=z2_target_um * 1e-6, a=float(-a_fine)))
        pos = stage.position
        cur_z, a1_fine = float(pos.z) * 1e6, float(pos.a)
        actual_step1 = cur_z - z1_um
        log["z_moves_um"].append(round(actual_step1, 4))

        # --- Pair 3 (and optional Pair 4): High-sensitivity fine tilt polish ---
        prev_z = z1_um
        prev_p = p2

        for fine_iter in range(2):
            if fine_iter > 0:
                a_fine = max(
                    math.radians(2.5),
                    min(
                        math.radians(8.0),
                        math.asin(min(1.0, 0.18 * state["fov_um"] / max(uncertainty, 0.5))),
                    ),
                )
                a1_fine = None

            try:
                p_cur, _, _, cur_z = _tilt_pair(
                    m,
                    stage,
                    optics,
                    state,
                    -a_fine,
                    a_fine,
                    cur_z,
                    log,
                    a1_known=a1_fine,
                    min_score=8.0,
                )
            except _MeasurementError as exc:
                log["retries"].append(f"fine{fine_iter}@{state['mag']:.0f}: {exc}")
                if state["mag"] > 12000.0:
                    state["mag"] = _select_mag(mag_ctrl, available_mags, 11000.0)
                    state["intensity"] = 0.90
                    state["exp_tuned"] = False
                    optics.intensity = state["intensity"]
                else:
                    lens.focus = 0.20
                p_cur, _, _, cur_z = _tilt_pair(
                    m, stage, optics, state, -a_fine, a_fine, cur_z, log, min_score=7.5
                )

            dz_base = cur_z - prev_z
            if (
                abs(dz_base) >= 3.0
                and len(log["pairs"]) >= 2
                and log["pairs"][-1]["mag"] == log["pairs"][-2]["mag"]
            ):
                slope_new = (p_cur - prev_p) / dz_base
                g_new = float(norm(slope_new))
                if 0.6 <= g_new <= 1.5 and float(np.dot(slope_new / g_new, axis)) > 0.9:
                    slope = slope_new
                    gain = g_new
                    axis = slope / gain
                    log["gain_refined"] = round(gain, 4)

            err_um = float(np.dot(p_cur, axis) / gain)
            transverse_um = float(norm(p_cur - axis * float(np.dot(p_cur, axis))) / gain)
            log["fine_err_um"] = round(err_um, 4)
            log["fine_transverse_um"] = round(transverse_um, 4)

            if transverse_um > max(0.30, 0.45 * abs(err_um)) and abs(err_um) > 0.3:
                log["retries"].append(
                    f"fine{fine_iter}_off_axis: err={err_um:.3f} trans={transverse_um:.3f}"
                )
                uncertainty = max(1.0, abs(err_um))
                continue

            converged = (
                a_fine >= math.radians(4.5)
                and abs(err_um) <= 0.9
                and transverse_um <= max(0.25, 0.35 * abs(err_um))
            )

            if converged:
                if abs(err_um) > 0.015:
                    step_um = float(np.clip(-err_um, -40.0, 40.0))
                    z_fin_um = float(np.clip(cur_z + step_um, -_Z_LIMIT_UM, _Z_LIMIT_UM))
                    stage.absolute_move(StagePosition(z=z_fin_um * 1e-6, a=0.0))
                    final_z_m = float(stage.position.z)
                    log["z_moves_um"].append(round(final_z_m * 1e6 - cur_z, 4))
                else:
                    stage.absolute_move(StagePosition(a=0.0))
                    final_z_m = cur_z * 1e-6
                at_zero_a = True
                reliable = True
                break

            step_um = float(np.clip(-err_um, -40.0, 40.0))
            z_next_um = float(np.clip(cur_z + step_um, -_Z_LIMIT_UM, _Z_LIMIT_UM))
            stage.absolute_move(StagePosition(z=z_next_um * 1e-6))
            new_z = float(stage.position.z) * 1e6
            actual_step = new_z - cur_z
            log["z_moves_um"].append(round(actual_step, 4))

            prev_z = cur_z
            prev_p = p_cur
            cur_z = new_z
            uncertainty = max(0.5, 0.15 * abs(actual_step))

    except _MeasurementError as exc:
        log["failure"] = str(exc)
    finally:
        try:
            if not at_zero_a:
                stage.absolute_move(StagePosition(a=0.0))
            if abs(float(stage.position.a)) > 1e-4:
                stage.absolute_move(StagePosition(a=0.0))
            if final_z_m is None:
                final_z_m = float(stage.position.z)
        finally:
            try:
                if focus_modified:
                    lens.focus = old_focus
            finally:
                try:
                    optics.intensity = old_intensity
                finally:
                    mag_ctrl.value = old_mag

    if z0_um is not None:
        log["net_z_move_um"] = round(final_z_m * 1e6 - z0_um, 4)
    return {
        "stage_z_m": final_z_m,
        "reliable": bool(reliable),
        "diagnostics": log,
    }
