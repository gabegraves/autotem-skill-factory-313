"""Eucentric-height alignment by calibrated specimen parallax.

Registration is validated against reversible X motion before measuring
height. Independent beam-tilt defocus and a fresh tilt bracket verify
the final position.

Synthetic regression checks covered both height signs, clipped illumination,
saturation, stationary images and absent Z response. The supplied experimental
seeds still require evaluation on the microscope.
"""

import math

import numpy as np
from numpy.linalg import norm
from scipy import fft, ndimage as ndi
from skimage.filters import threshold_otsu

from autoscript_tem_microscope_client.enumerations import CameraType, FocusMethod
from autoscript_tem_microscope_client.structures import (
    RunBeamTiltAutoFocusSettings,
    StagePosition,
)


SKILL = {
    "name": "eucentric_height",
    "task": "eucentric_height",
    "instrument": "TEM",
    "description": (
        "Calibrate specimen motion under controlled illumination, "
        "minimize alpha-tilt parallax, and verify beam-tilt defocus."
    ),
    "parameters": {},
}


class _Retry(Exception):
    """Repeat a measurement under different imaging conditions."""


class _Stop(Exception):
    """The available measurements cannot support another correction."""


# Conservative working ceiling for the binned BM-Ceta image.
_COUNT_LIMIT = 239000.0
_MAX_SATURATED = 0.001


def _image(m, exposure, diagnostics):
    """Acquire a frame and identify the illuminated detector interior."""
    image = m.acquisition.acquire_camera_image(
        CameraType.BM_CETA, 512, float(exposure)
    )
    diagnostics["frames"] += 1

    px = float(image.metadata.binary_result.pixel_size.x) * 1e6
    raw = image.data.astype(np.float32)

    if not (0.0 < px < math.inf and np.isfinite(raw).all()):
        raise _Retry("invalid_image")

    high = raw >= _COUNT_LIMIT
    hot = high | (raw > np.percentile(raw, 99.9))

    # Remove isolated detector defects before estimating the illumination
    # envelope. Exclude extended clipped regions from registration.
    clean = raw.copy()
    if hot.any():
        bad = ndi.maximum_filter(hot, size=7)
        median = ndi.median_filter(raw, size=3)
        clean[bad] = median[bad]
        clean[high] = np.median(raw)

    smooth = ndi.gaussian_filter(clean, 6.0)
    p90, upper = np.percentile(smooth, [90.0, 99.5])

    # A uniform, fully illuminated specimen can have a high Otsu threshold.
    # Bound it by the measured bright-field intensity in that case.
    threshold = max(
        10.0,
        0.23 * upper,
        min(0.55 * p90, float(threshold_otsu(smooth))),
    )
    lit = smooth > threshold

    # Erode the illuminated area by approximately 4.5% of the frame width.
    # The stationary beam boundary must stay outside the analysis support.
    interior = ndi.minimum_filter(
        lit, size=45, mode="constant", cval=0
    )
    interior &= ~ndi.maximum_filter(high, size=9)

    diagnostics.update(
        exposure_s=float(exposure),
        coverage=float(lit.mean()),
        interior_fraction=float(interior.mean()),
        saturated_fraction=float(high.mean()),
        p90=float(p90),
    )

    return clean, interior, px


def _view(m, target, spread, diagnostics):
    """Establish a usable field and exposure before moving the stage."""
    optics = m.optics
    mag = optics.magnification

    choice = min(
        (v for v in mag.available_values if float(v.nominal) > 0.0),
        key=lambda v: abs(math.log(float(v.nominal) / target)),
    )
    mag.value = choice
    optics.focusing.tem.focus = 0.0

    nominal = float(choice.nominal)
    width = spread * 7300.0 / nominal
    exposure = 0.08
    adjusted = False
    previous = None

    for _ in range(7):
        intensity = float(min(0.98, 0.46 + width))

        if intensity != previous:
            optics.intensity = intensity
            previous = intensity

        data, mask, px = _image(m, exposure, diagnostics)
        saturated = diagnostics["saturated_fraction"]

        if diagnostics["coverage"] < 0.70 or mask.mean() < 0.48:
            if intensity >= 0.98 and saturated < _MAX_SATURATED:
                raise _Retry("clipped_field")

            width *= 1.45
            adjusted = False

            if saturated >= _MAX_SATURATED:
                exposure = max(0.001, exposure * 0.4)

            diagnostics["retries"].append("widen_illumination")
            continue

        if saturated >= _MAX_SATURATED:
            exposure = max(0.001, exposure * 0.3)
            adjusted = True
            diagnostics["retries"].append("reduce_exposure")
            continue

        # Set a useful electron budget while retaining detector headroom.
        p90 = diagnostics["p90"]

        if not adjusted and not 45000.0 <= p90 <= 135000.0:
            new_exposure = float(np.clip(
                exposure * 85000.0 / max(p90, 1.0),
                0.001,
                0.9,
            ))
            adjusted = True

            if abs(new_exposure - exposure) > 0.005:
                exposure = new_exposure
                continue

        break
    else:
        raise _Retry("no_usable_exposure")

    diagnostics.update(
        intensity=intensity,
        pixel_size_nm=float(px * 1000.0),
        pilot_coverage=diagnostics["coverage"],
        pilot_interior_fraction=float(mask.mean()),
        magnification=nominal,
    )

    def grab():
        frame, valid, size = _image(m, exposure, diagnostics)
        common = valid & mask

        if abs(size / px - 1.0) > 0.01:
            raise _Retry("pixel_scale_changed")

        if common.mean() < 0.42:
            raise _Retry("illuminated_field_changed")

        if diagnostics["saturated_fraction"] >= _MAX_SATURATED:
            raise _Retry("clipping_during_measurement")

        return frame, common

    field = float(px * min(data.shape) * math.sqrt(mask.mean()))
    return grab, (data, mask), px, field


def _detail(image, mask, broad):
    """Extract specimen contrast without introducing a beam-edge signal."""
    if broad:
        # Normalized convolution prevents dark exterior pixels from
        # leaking into the low-frequency background estimate.
        weights = mask.astype(np.float32)
        background = ndi.gaussian_filter(image * weights, 22.0)
        background /= np.maximum(
            ndi.gaussian_filter(weights, 22.0), 1e-5
        )
        signal = ndi.gaussian_filter(image, 2.0)
    else:
        # Preserve narrow specimen fringes when they remain visible.
        background = ndi.gaussian_filter(
            image, 4.0, truncate=3.0
        )
        signal = image

    detail = signal / np.maximum(background, 1.0) - 1.0
    values = detail[mask]

    if values.size == 0:
        raise _Retry("empty_interior")

    scale = float(values.std())

    if not math.isfinite(scale) or scale < 1e-7:
        raise _Retry("blank_specimen")

    detail = np.clip(
        (detail - float(values.mean())) / scale,
        -6.0,
        6.0,
    )

    taper = ndi.gaussian_filter(mask.astype(np.float32), 5.0)
    return detail * mask * taper


def _shift(first, second, diagnostics, expected=None):
    """Measure specimen displacement in camera row and column pixels."""
    mask = first[1] & second[1]

    if mask.mean() < 0.40:
        raise _Retry("insufficient_illuminated_overlap")

    radius = int(0.44 * min(mask.shape))
    size = tuple(fft.next_fast_len(2 * n) for n in mask.shape)
    indices = np.arange(-radius, radius + 1)

    # Partial whitening preserves weak structure in noisy images.
    # Retry with a broader spatial band when fine detail is defocused.
    for broad in (False, True):
        a = _detail(first[0], mask, broad)
        b = _detail(second[0], mask, broad)

        cross = fft.rfft2(b, s=size) * fft.rfft2(a, s=size).conj()
        power = np.abs(cross)
        cross /= np.sqrt(power + 0.15 * power.mean() + 1e-12)

        # Zero padding gives linear correlation without wrapped shifts.
        correlation = fft.irfft2(cross, s=size)
        region = correlation[np.ix_(indices, indices)]

        if expected is not None:
            # A known translation cannot produce a zero displacement.
            # Genuine zero parallax remains valid during tilt measurements.
            region[
                radius - 2:radius + 3,
                radius - 2:radius + 3,
            ] = 0.0

        i, j = np.unravel_index(region.argmax(), region.shape)
        peak = float(region[i, j])
        noise = float(region.std())

        if not math.isfinite(peak) or noise <= 1e-12:
            continue

        score = (peak - float(region.mean())) / noise

        if (
            not math.isfinite(score)
            or score < 5.8
            or min(i, j, 2 * radius - i, 2 * radius - j) < 1
        ):
            continue

        shift = np.array(
            [i - radius, j - radius],
            dtype=np.float64,
        )

        # Fit the peak locally for subpixel displacement.
        for k, (p, line) in enumerate(
            ((i, region[:, j]), (j, region[i]))
        ):
            left = float(line[p - 1])
            right = float(line[p + 1])
            curvature = 2.0 * peak - left - right

            if curvature > 1e-12:
                shift[k] += float(np.clip(
                    0.5 * (right - left) / curvature,
                    -0.5,
                    0.5,
                ))

        # Reject ambiguous matches from repeating structures.
        region[
            max(0, i - 8):i + 9,
            max(0, j - 8):j + 9,
        ] = -np.inf

        if float(region.max()) > 0.96 * peak:
            continue

        if expected is not None:
            if abs(float(norm(shift)) / expected - 1.0) > 0.10:
                continue

        diagnostics["registration_confidence"] = float(score)
        diagnostics["broad_bandpass"] = bool(broad)
        return shift

    if expected is not None:
        raise _Retry("fixed_pattern_lock")

    raise _Retry("ambiguous_registration")


def _pilot(stage, grab, reference, px, diagnostics):
    """Validate registration against a known reversible X displacement."""
    original_x = float(stage.position.x)
    step = float(np.clip(48.0 * px, 0.5, 1.0))

    try:
        stage.relative_move(StagePosition(x=step * 1e-6))
        dx = (float(stage.position.x) - original_x) * 1e6

        if abs(dx / step - 1.0) > 0.15:
            raise _Retry("short_x_move")

        moved = grab()
    finally:
        stage.absolute_move(StagePosition(x=original_x))

    forward = _shift(
        reference, moved, diagnostics, expected=dx / px
    )

    return_error = (float(stage.position.x) - original_x) * 1e6
    back = return_error - dx

    if back >= 0.0:
        raise _Retry("x_return_failed")

    reverse = _shift(
        moved, grab(), diagnostics, expected=-back / px
    )

    # Check signed direction and scale without assuming any particular
    # relationship between camera axes and stage axes.
    mismatch = float(norm(reverse / back - forward / dx) * px)

    diagnostics.update(
        x_step_um=float(dx),
        x_return_error_um=float(return_error),
        x_gain=float(norm(forward) * px / dx),
        x_reversal_mismatch=mismatch,
    )

    if mismatch > 0.10:
        raise _Retry("x_axis_mismatch")

    axis = forward - reverse

    if norm(axis) < 1.0:
        raise _Retry("indeterminate_x_axis")

    axis /= norm(axis)
    diagnostics["x_axis_rc"] = axis.tolist()
    diagnostics["xy_calibrated"] = True

    return axis


def _tilt(stage, grab, px, angle, diagnostics, bracket=False):
    """Measure a rotation-independent apparent height vector in micrometres."""
    def at(alpha):
        stage.absolute_move(StagePosition(a=float(alpha)))
        return grab()

    try:
        minus = at(-angle)
        plus = at(angle)
        shift = _shift(minus, plus, diagnostics)

        if bracket:
            # Reverse acquisition order to cancel approximately linear drift.
            minus_again = at(-angle)
            reverse = _shift(plus, minus_again, diagnostics)

            closure = float(norm(shift + reverse) * px)
            diagnostics["closure_um"] = closure

            if closure > max(3.0 * px, 0.06):
                raise _Retry("tilt_pair_did_not_close")

            shift = 0.5 * (shift - reverse)

        vector = shift * px / (2.0 * math.sin(angle))

        diagnostics["last_tilt_deg"] = float(math.degrees(angle))
        diagnostics["last_shift_px"] = shift.tolist()

        return vector
    finally:
        stage.absolute_move(StagePosition(a=0.0))


def _calibrate(stage, grab, px, angle, x_axis, diagnostics):
    """Determine signed Z response from measured changes in parallax."""
    initial = _tilt(
        stage, grab, px, angle, diagnostics
    )
    origin = float(stage.position.z)

    diagnostics["initial_parallax_um"] = float(norm(initial))

    # Choose the probe direction from observed parallax. The empirical
    # slope below resolves camera handedness and the actual stage-Z sign.
    transverse_axis = np.array([-x_axis[1], x_axis[0]])
    projection = float(initial @ transverse_axis)
    sign = -1.0 if projection > 0.0 else 1.0

    for offset in (12.0 * sign, -25.0 * sign):
        keep = False

        try:
            stage.absolute_move(
                StagePosition(z=origin + offset * 1e-6)
            )
            dz = (float(stage.position.z) - origin) * 1e6

            if abs(dz / offset - 1.0) > 0.25:
                raise _Retry("short_z_probe")

            # Keep the full coarse angle for the larger probe.
            current = _tilt(
                stage, grab, px, angle, diagnostics
            )

            slope = (current - initial) / dz
            gain = float(norm(slope))

            diagnostics.update(
                z_probe_um=float(dz),
                z_response_gain=gain,
                probe_shift_px=float(
                    norm(current - initial)
                    * 2.0 * math.sin(angle) / px
                ),
                expected_probe_shift_px=float(
                    abs(dz) * 2.0 * math.sin(angle) / px
                ),
            )

            if not math.isfinite(gain):
                raise _Retry("invalid_z_gain")

            if gain < 0.35:
                if abs(offset) == 25.0:
                    raise _Stop("fixed_pattern_lock")
                raise _Retry("weak_z_response")

            if not 0.5 <= gain <= 1.6:
                raise _Retry("inconsistent_z_gain")

            direction = slope / gain
            transverse = initial - direction * (initial @ direction)

            if norm(transverse) > max(
                1.5, 0.12 * norm(initial)
            ):
                raise _Retry("transverse_motion")

            diagnostics.update(
                z_axis_rc=direction.tolist(),
                initial_error_um=float(initial @ direction / gain),
            )

            keep = True
            return current, slope

        except _Retry as exc:
            if abs(offset) == 25.0:
                raise

            diagnostics["retries"].append(str(exc))

        finally:
            # Rejected probes must never become persistent corrections.
            if not keep:
                stage.absolute_move(StagePosition(z=origin))

    raise _Retry("z_calibration_failed")


def _correct(m, grab, px, field, coarse, current, slope, diagnostics):
    """Apply calibrated corrections and measure the remaining parallax."""
    stage = m.specimen.stage
    gain = float(norm(slope))
    axis = slope / gain

    for _ in range(4):
        error = float(current @ axis / gain)

        if not math.isfinite(error) or abs(error) > 80.0:
            raise _Retry("implausible_height")

        previous = current
        actual = 0.0

        if abs(error) > 0.045:
            z = float(stage.position.z)

            stage.relative_move(
                StagePosition(z=-error * 1e-6)
            )

            actual = (float(stage.position.z) - z) * 1e6

            if abs(actual + error) > max(
                0.2, 0.2 * abs(error)
            ):
                raise _Retry("z_travel_mismatch")

            diagnostics["corrections"] += 1
            diagnostics["correction_steps_um"].append(float(actual))

        diagnostics["estimated_residual_um"] = None

        # Increase sensitivity as the expected remaining error decreases.
        angle = max(
            coarse,
            math.asin(min(
                math.sin(math.radians(8.0)),
                0.10 * field / max(3.0, 0.18 * abs(error)),
            )),
        )

        trials = (
            (angle, 0.0),
            (max(coarse, angle / 2.0), 15e-6),
        )

        for trial, contrast in trials:
            try:
                # A nearly focused phase specimen can lose image contrast.
                # A temporary lens offset changes visibility without
                # changing the mechanical position of the tilt axis.
                if contrast:
                    m.optics.focusing.tem.focus = contrast

                current = _tilt(
                    stage,
                    grab,
                    px,
                    trial,
                    diagnostics,
                    bracket=True,
                )

                transverse = current - axis * (current @ axis)

                if norm(transverse) > max(
                    0.35, 0.15 * norm(current)
                ):
                    raise _Retry("off_axis_residual")

                break

            except _Retry as exc:
                if contrast:
                    raise

                diagnostics["retries"].append(str(exc))

            finally:
                if contrast:
                    m.optics.focusing.tem.focus = 0.0

        # An independently observed large correction can improve the
        # response estimate, provided its direction and gain agree.
        if abs(actual) >= 3.0:
            observed = (current - previous) / actual
            observed_gain = float(norm(observed))

            if (
                0.65 * gain <= observed_gain <= 1.35 * gain
                and float(observed @ axis) > 0.95 * observed_gain
            ):
                slope = 0.5 * (slope + observed)
                gain = float(norm(slope))
                axis = slope / gain
                diagnostics["z_response_gain"] = gain

        residual = float(norm(current) / gain)
        diagnostics["estimated_residual_um"] = residual

        if residual < 0.25:
            return

        if residual > max(0.6, 0.65 * abs(error)):
            raise _Retry("poor_z_response")

    raise _Retry("residual_too_large")


def _verify(m, diagnostics):
    """Verify height using fresh parallax and independent beam-tilt focus."""
    # Re-establish an illuminated field at higher magnification. This
    # measurement does not depend on the fitted coarse camera direction.
    for target in (36000.0, 21500.0, 98000.0):
        try:
            grab, _, px, _ = _view(
                m, target, 0.22, diagnostics
            )

            height = _tilt(
                m.specimen.stage,
                grab,
                px,
                math.radians(6.0),
                diagnostics,
                bracket=True,
            )
            break

        except _Retry as exc:
            diagnostics["retries"].append(str(exc))

    else:
        raise _Stop("verification_unavailable")

    residual = float(norm(height))

    diagnostics.update(
        verification_um=residual,
        verification_angle_deg=6.0,
        verified_shift_um=float(
            residual * 2.0 * math.sin(math.radians(6.0))
        ),
    )

    if residual > 0.40:
        raise _Retry("verification_parallax")

    # Measure defocus at the standard objective setting. Objective-only
    # mode keeps the calibrated mechanical height unchanged.
    lens = m.optics.focusing.tem
    lens.focus = 0.0

    try:
        settings = RunBeamTiltAutoFocusSettings(
            camera_detector=CameraType.BM_CETA,
            size=512,
            exposure_time=float(diagnostics["exposure_s"]),
            maximum_iterations=1,
            focus_method=FocusMethod.OBJECTIVE_LENS,
            iterate_to_defocus=0.0,
        )

        result = m.auto_functions.run_beam_tilt_auto_focus(
            settings
        )
        focus = float(result.defocus) * 1e6

    except Exception as exc:
        diagnostics["focus_error"] = str(exc)[:200]
        raise _Stop("focus_measurement_unavailable") from exc

    finally:
        lens.focus = 0.0

    if not math.isfinite(focus):
        raise _Stop("invalid_defocus")

    diagnostics["defocus_um"] = focus
    diagnostics["focus_parallax_difference_um"] = float(
        abs(abs(focus) - residual)
    )

    if abs(focus) > 1.0:
        raise _Retry("focus_disagreement")

    diagnostics["estimated_residual_um"] = residual


def run(microscope, **params) -> dict:
    stage = microscope.specimen.stage
    optics = microscope.optics
    mag = optics.magnification
    lens = optics.focusing.tem

    old_mag = mag.value
    old_focus = float(lens.focus)
    old_intensity = float(optics.intensity)
    start_z = float(stage.position.z)

    diagnostics = {
        "frames": 0,
        "estimated_residual_um": None,
        "z_response_gain": None,
        "corrections": 0,
        "correction_steps_um": [],
        "registration_confidence": 0.0,
        "xy_calibrated": False,
        "retries": [],
    }

    reliable = False

    # Change illumination, magnification and angular sensitivity on
    # backtracking. Avoid repeating an identical failed measurement.
    views = (
        (7300.0, 0.22, 1.00),
        (11000.0, 0.20, 0.85),
        (7300.0, 0.18, 0.55),
        (21500.0, 0.21, 0.80),
    )

    try:
        stage.absolute_move(StagePosition(a=0.0))

        for target, spread, factor in views:
            try:
                diagnostics["xy_calibrated"] = False

                grab, reference, px, field = _view(
                    microscope, target, spread, diagnostics
                )

                x_axis = _pilot(
                    stage, grab, reference, px, diagnostics
                )

                # Reserve sufficient specimen overlap for tens of
                # micrometres of initial error and the larger Z probe.
                angle = math.asin(
                    min(0.035, factor * field / 440.0)
                )

                diagnostics.update(
                    coarse_magnification=diagnostics["magnification"],
                    coarse_angle_deg=float(math.degrees(angle)),
                    coarse_field_um=float(field),
                )

                current, slope = _calibrate(
                    stage,
                    grab,
                    px,
                    angle,
                    x_axis,
                    diagnostics,
                )

                _correct(
                    microscope,
                    grab,
                    px,
                    field,
                    angle,
                    current,
                    slope,
                    diagnostics,
                )

                _verify(microscope, diagnostics)
                reliable = True
                break

            except _Retry as exc:
                diagnostics["retries"].append(str(exc))

            except _Stop as exc:
                diagnostics["retries"].append(str(exc))
                break

    finally:
        try:
            stage.absolute_move(StagePosition(a=0.0))
        finally:
            try:
                mag.value = old_mag
            finally:
                try:
                    lens.focus = old_focus
                finally:
                    optics.intensity = old_intensity

    final_z = float(stage.position.z)
    net_move = float((final_z - start_z) * 1e6)
    diagnostics["net_z_move_um"] = net_move

    if (
        reliable
        and abs(net_move) < 0.001
        and abs(diagnostics.get("initial_error_um", 0.0)) > 1.0
    ):
        reliable = False
        diagnostics["failure"] = "zero_net_actuation"

    elif not reliable:
        diagnostics["failure"] = (
            diagnostics["retries"][-1]
            if diagnostics["retries"]
            else "height_verification_incomplete"
        )

    return {
        "stage_z_m": final_z,
        "reliable": bool(reliable),
        "diagnostics": diagnostics,
    }
