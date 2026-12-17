import math

import numpy as np
from numpy.linalg import norm
from scipy import fft, ndimage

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
        "Establish spread illumination, validate specimen registration with "
        "a reversible stage translation, calibrate the Z response, and "
        "minimize specimen displacement under symmetric alpha tilts."
    ),
    "parameters": {},
}


class _Retry(Exception):
    """The measurement requires different imaging conditions."""


class _Saturated(_Retry):
    """The detector exposure must be reduced."""


def _frame(m, exposure, log, pilot=None):
    """Acquire a frame and isolate its illuminated specimen interior."""
    image = m.acquisition.acquire_camera_image(
        CameraType.BM_CETA, 512, float(exposure)
    )
    px = float(image.metadata.binary_result.pixel_size.x) * 1e6
    data = np.asarray(image.data, dtype=np.float64)

    log["frames"] += 1

    if not (0.0 < px < math.inf and np.isfinite(data).all()):
        raise _Retry("invalid image or pixel size")

    # Use a conservative Ceta count limit even when the binned detector
    # representation can store considerably larger values.
    saturated = data >= 239000.0
    log["saturated_fraction"] = float(saturated.mean())

    if log["saturated_fraction"] >= 0.001:
        raise _Saturated("detector saturation")

    # Exclude isolated saturated pixels before estimating the illumination.
    smooth = ndimage.gaussian_filter(
        np.where(saturated, 0.0, data), 2.0
    )
    bright = float(np.percentile(smooth, 90))
    upper = float(np.percentile(smooth, 99.9))

    if bright < 10.0 or bright < 0.1 * upper:
        raise _Retry("dark field or narrow beam")

    lit = smooth > 0.5 * bright
    lit_median = float(np.median(smooth[lit]))

    valid = (smooth > 0.5 * lit_median) & ~saturated

    # A large isolated maximum may indicate an additional detector
    # artifact. Avoid masking ordinary maxima in nearly uniform frames.
    maximum = float(data.max())
    if maximum > 1.5 * bright:
        valid &= data < 0.98 * maximum

    # Erode the beam boundary and saturated regions by ten pixels.
    valid = ndimage.minimum_filter(
        valid, size=21, mode="constant", cval=0
    )

    if pilot is not None:
        valid &= pilot

    log["coverage"] = float(valid.mean())
    if log["coverage"] < 0.60:
        raise _Retry("insufficient illuminated interior")

    # Remove the multiplicative illumination envelope. Restrict the
    # background filter support to the erosion margin.
    background = ndimage.gaussian_filter(
        data, 4.0, truncate=2.5
    )
    fine = ndimage.gaussian_filter(data, 0.85)
    detail = fine / np.maximum(background, 1.0) - 1.0

    interior = detail[valid]
    scale = float(interior.std())

    if not np.isfinite(scale) or scale < 1e-8:
        raise _Retry("blank specimen field")

    detail = np.clip(
        (detail - float(interior.mean())) / scale, -4.0, 4.0
    )

    # Taper the mask boundary so the stationary illumination outline
    # contributes little to the correlation.
    weight = ndimage.gaussian_filter(valid.astype(np.float64), 3.0)
    detail *= valid * weight

    return detail, px, valid


def _shift(first, second, log):
    """Measure specimen displacement in camera row and column pixels."""
    shape = tuple(
        fft.next_fast_len(2 * length) for length in first.shape
    )

    # Zero padding makes the correlation linear. Both input images have
    # already been normalized and masked independently.
    cross = (
        fft.rfft2(second, s=shape)
        * fft.rfft2(first, s=shape).conj()
    )
    power = np.abs(cross)
    cross /= np.sqrt(power + 0.15 * power.mean() + 1e-20)

    corr = fft.fftshift(fft.irfft2(cross, s=shape))

    radius = int(0.39 * min(first.shape))
    cy, cx = (length // 2 for length in shape)
    region = corr[
        cy - radius:cy + radius + 1,
        cx - radius:cx + radius + 1,
    ]

    iy, ix = np.unravel_index(region.argmax(), region.shape)
    peak = float(region[iy, ix])
    noise = float(region.std())
    score = (peak - float(region.mean())) / max(noise, 1e-20)

    log["registration_confidence"] = float(score)

    if (
        not np.isfinite(score)
        or score < 6.5
        or min(iy, ix, 2 * radius - iy, 2 * radius - ix) == 0
    ):
        raise _Retry("weak or out-of-range registration peak")

    def offset(left, right):
        curvature = 2.0 * peak - left - right
        if curvature <= 1e-20:
            return 0.0
        return float(np.clip(
            0.5 * (right - left) / curvature, -0.5, 0.5
        ))

    shift = np.array([
        iy - radius + offset(region[iy - 1, ix], region[iy + 1, ix]),
        ix - radius + offset(region[iy, ix - 1], region[iy, ix + 1]),
    ], dtype=np.float64)

    region[
        max(0, iy - 7):iy + 8,
        max(0, ix - 7):ix + 8,
    ] = -np.inf

    if float(region.max()) > 0.96 * peak:
        raise _Retry("ambiguous specimen registration")

    return shift


def _pilot(m, exposure, log):
    """Validate registration against a known, reversible Y translation."""
    stage = m.specimen.stage
    reference, px, mask = _frame(m, exposure, log)
    field = min(reference.shape) * px

    dy_um = min(0.6, 0.10 * field)
    original_y = float(stage.position.y)

    try:
        stage.absolute_move(
            StagePosition(y=original_y + dy_um * 1e-6)
        )
        moved = _frame(m, exposure, log, mask)[0]
    finally:
        stage.absolute_move(StagePosition(y=original_y))

    forward = _shift(reference, moved, log)
    response = float(norm(forward) * px / dy_um)

    log["pixel_size_nm"] = float(px * 1000.0)
    log["field_um"] = float(field)
    log["y_response"] = response

    if not 0.85 <= response <= 1.15:
        raise _Retry("registration did not follow stage Y")

    returned = _frame(m, exposure, log, mask)[0]
    reverse = _shift(moved, returned, log)

    # Camera rotation is unknown. The return movement must reproduce
    # the measured camera direction with the opposite sign.
    closure = float(norm(reverse + forward) / norm(forward))
    log["y_closure_fraction"] = closure

    if closure > 0.15:
        raise _Retry("inconsistent Y translation reversal")

    log["y_axis_rc"] = (forward / norm(forward)).tolist()
    log["pilot_coverage"] = float(mask.mean())

    return mask, px, field


def _tilt(m, angle, exposure, mask, px, log, bracket=False):
    """Return the apparent height vector in micrometres."""
    stage = m.specimen.stage

    def at(alpha):
        stage.absolute_move(StagePosition(a=float(alpha)))
        return _frame(m, exposure, log, mask)[0]

    try:
        minus = at(-angle)
        plus = at(angle)
        shift = _shift(minus, plus, log)

        if bracket:
            # Opposite acquisition order cancels approximately linear
            # specimen drift during the verification measurement.
            minus_again = at(-angle)
            reverse = _shift(plus, minus_again, log)

            closure_um = float(norm(shift + reverse) * px)
            log["tilt_closure_um"] = closure_um

            if closure_um > 0.12:
                raise _Retry("inconsistent tilt bracket")

            shift = 0.5 * (shift - reverse)
    finally:
        stage.absolute_move(StagePosition(a=0.0))

    log["tilts"].append({
        "angle_deg": float(math.degrees(angle)),
        "shift_px": shift.tolist(),
        "shift_um": float(norm(shift) * px),
        "bracket": bool(bracket),
    })

    return shift * px / (2.0 * math.sin(angle))


def _focus(m, exposure, log, stage_z=False):
    """Measure best objective focus or perform beam-tilt Z recovery."""
    try:
        lens = m.optics.focusing.tem
        old_focus = float(lens.focus)
    except AttributeError:
        return None

    try:
        # Establish the eucentric objective setting independently of
        # any previous objective-focus compensation.
        lens.focus = 0.0

        settings = RunBeamTiltAutoFocusSettings(
            camera_detector=CameraType.BM_CETA,
            size=512,
            exposure_time=float(exposure),
            maximum_iterations=3,
            focus_method=(
                FocusMethod.STAGE_Z
                if stage_z
                else FocusMethod.OBJECTIVE_LENS
            ),
            iterate_to_defocus=0.0,
        )

        try:
            m.auto_functions.run_beam_tilt_auto_focus(settings)
        except Exception as exc:
            # Beam-tilt autofocus can reject fields containing vacuum
            # or insufficient specimen contrast.
            log["focus_error"] = str(exc)[:160]
            return None

        value_um = float(lens.focus) * 1e6
        return value_um if math.isfinite(value_um) else None
    finally:
        lens.focus = old_focus


def _correct(m, mask, px, field, exposure, factor, log):
    """Calibrate signed Z sensitivity and close the tilt-parallax loop."""
    stage = m.specimen.stage

    # A 50 um height error produces roughly one fifth of the field
    # displacement at the nominal coarse angle.
    angle = math.asin(min(0.04, field * factor / 500.0))

    def measure(alpha, bracket=False):
        return _tilt(
            m, alpha, exposure, mask, px, log, bracket=bracket
        )

    initial = measure(angle)
    original_z = float(stage.position.z)
    probe_um = -12.0 if original_z > 0.0 else 12.0

    log["estimated_residual_um"] = None
    accepted = False

    try:
        stage.relative_move(StagePosition(z=probe_um * 1e-6))
        current = measure(angle)

        # Differencing the two measurements determines both the sign
        # and camera orientation of the physical Z response.
        slope = (current - initial) / probe_um
        gain = float(norm(slope))
        log["z_response_gain"] = gain

        initial_shift_px = float(
            norm(initial) * 2.0 * math.sin(angle) / px
        )

        if gain < 0.35 and initial_shift_px < 1.0:
            raise _Retry("static beam lock")

        if not np.isfinite(gain) or not 0.55 <= gain <= 1.6:
            raise _Retry("inconsistent Z response")

        axis = slope / gain
        transverse = initial - initial.dot(axis) * axis

        if norm(transverse) > max(1.5, 0.12 * norm(initial)):
            raise _Retry("tilt and Z probe axes disagree")

        log["z_axis_rc"] = axis.tolist()
        accepted = True

    finally:
        # Invalid probes are reversible. A valid probe becomes the
        # starting point of the correction, saving a redundant move.
        if not accepted:
            stage.absolute_move(StagePosition(z=original_z))

    verify_angle = math.radians(6.0)

    for _ in range(5):
        error_um = float(current.dot(axis) / gain)
        step_um = float(np.clip(-error_um, -80.0, 80.0))

        if abs(step_um) > 0.04:
            log["estimated_residual_um"] = None
            stage.relative_move(StagePosition(z=step_um * 1e-6))
            log["corrections"] += 1
            log["correction_steps_um"].append(step_um)

        # Increase angular sensitivity while retaining enough overlap
        # to recover from an imperfect first correction.
        uncertainty_um = max(
            0.12 * abs(step_um),
            abs(error_um + step_um),
            0.5,
        )
        trial_angle = min(
            verify_angle,
            math.asin(min(1.0, 0.13 * field / uncertainty_um)),
        )

        try:
            current = measure(
                trial_angle, bracket=(trial_angle == verify_angle)
            )
        except _Saturated:
            raise
        except _Retry:
            if trial_angle <= angle:
                raise

            # Backtrack to a smaller tilt before changing the view.
            trial_angle = max(angle, trial_angle / 3.0)
            current = measure(trial_angle)

        residual_um = float(norm(current) / gain)
        log["estimated_residual_um"] = residual_um

        transverse = current - current.dot(axis) * axis
        if norm(transverse) > max(0.4, 0.15 * norm(current)):
            raise _Retry("off-axis motion after Z correction")

        # Require a fresh, larger-angle, reversed-order measurement.
        # A small projected residual alone cannot establish convergence.
        if trial_angle == verify_angle and residual_um < 0.22:
            verified_shift_um = float(
                norm(current) * 2.0 * math.sin(trial_angle)
            )
            log["verified_shift_um"] = verified_shift_um
            log["verification_angle_deg"] = float(
                math.degrees(trial_angle)
            )

            if verified_shift_um <= 0.2:
                return

    raise _Retry("residual did not converge")


def run(microscope, **params) -> dict:
    m = microscope
    stage = m.specimen.stage
    optics = m.optics
    mag = optics.magnification

    original_mag = mag.value
    original_intensity = float(optics.intensity)
    original_z = float(stage.position.z)

    choices = [
        value for value in mag.available_values
        if float(value.nominal) > 0.0
    ]

    log = {
        "estimated_residual_um": None,
        "z_response_gain": None,
        "corrections": 0,
        "correction_steps_um": [],
        "registration_confidence": 0.0,
        "frames": 0,
        "tilts": [],
        "retries": [],
        "focus_recovery_used": False,
    }

    reliable = False
    exposure = 0.12

    try:
        stage.absolute_move(StagePosition(a=0.0))

        # Establish spread illumination first. At higher magnifications
        # the smaller specimen field requires less condenser spread.
        views = [
            (7300.0, 0.90, 1.00),
            (11000.0, 0.80, 0.65),
            (22000.0, 0.70, 1.15),
            (40000.0, 0.64, 0.80),
        ]

        for target, intensity, factor in views:
            selected = min(
                choices,
                key=lambda value: abs(
                    math.log(float(value.nominal) / target)
                ),
            )

            mag.value = selected
            optics.intensity = float(intensity)

            log["magnification"] = float(selected.nominal)
            log["intensity"] = float(intensity)

            try:
                try:
                    mask, px, field = _pilot(m, exposure, log)
                except _Saturated as exc:
                    log["retries"].append(str(exc))
                    exposure = max(0.001, exposure / 4.0)
                    mask, px, field = _pilot(m, exposure, log)

                # Acquire an independent focus reference once a usable
                # specimen field has been established.
                if "focus_before_um" not in log:
                    log["focus_before_um"] = _focus(m, exposure, log)

                _correct(
                    m, mask, px, field, exposure, factor, log
                )
                reliable = True
                break

            except _Retry as exc:
                log["retries"].append(str(exc))

                if isinstance(exc, _Saturated):
                    exposure = max(0.001, exposure / 2.0)

        if not reliable:
            # Recover with beam-tilt parallax under spread illumination.
            # Independently verify the resulting stage height using a
            # fresh translation calibration and symmetric tilt sequence.
            optics.intensity = 0.72
            log["intensity"] = 0.72

            try:
                _frame(m, exposure, log)
                before_z = float(stage.position.z)

                log["focus_recovery_used"] = True
                _focus(m, exposure, log, stage_z=True)

                dz_um = (
                    float(stage.position.z) - before_z
                ) * 1e6
                log["focus_step_um"] = float(dz_um)

                if abs(dz_um) > 0.001:
                    log["corrections"] += 1
                    log["correction_steps_um"].append(float(dz_um))

                log["estimated_residual_um"] = None

                mask, px, field = _pilot(m, exposure, log)
                _correct(
                    m, mask, px, field, exposure, 0.70, log
                )
                reliable = True

            except _Retry as exc:
                log["retries"].append(str(exc))

        if reliable and log.get("focus_before_um") is not None:
            after_um = _focus(m, exposure, log)
            log["focus_after_um"] = after_um

            if after_um is not None:
                before_um = abs(log["focus_before_um"])
                log["focus_improved"] = bool(
                    abs(after_um) <= max(0.5, 0.25 * before_um)
                )

                if not log["focus_improved"]:
                    log["retries"].append(
                        "independent focus check disagrees with tilt result"
                    )
                    reliable = False

    finally:
        try:
            stage.absolute_move(StagePosition(a=0.0))
        finally:
            try:
                mag.value = original_mag
            finally:
                optics.intensity = original_intensity

    final_z = float(stage.position.z)
    log["net_z_move_um"] = float((final_z - original_z) * 1e6)
    log["exposure_s"] = float(exposure)

    return {
        "stage_z_m": final_z,
        "reliable": bool(reliable),
        "diagnostics": log,
    }
