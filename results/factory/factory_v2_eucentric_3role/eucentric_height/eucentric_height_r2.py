import math

import numpy as np
from numpy.linalg import norm
from scipy import fft, ndimage
from skimage.registration import phase_cross_correlation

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
        "Calibrate the signed stage Z response from symmetric alpha-tilt "
        "parallax, minimize specimen motion, and independently verify "
        "height using beam-tilt focus measurements."
    ),
    "parameters": {},
}


class _Retry(Exception):
    """The measurement requires different imaging conditions."""


_LIMIT = 239000.0
_VERIFY = math.radians(6.0)


def _image(m, exposure, log):
    """Acquire a frame and identify the illuminated detector interior."""
    image = m.acquisition.acquire_camera_image(
        CameraType.BM_CETA, 512, float(exposure)
    )
    log["frames"] += 1

    px = float(image.metadata.binary_result.pixel_size.x) * 1e6
    data = np.asarray(image.data, dtype=np.float32)

    if not (0.0 < px < math.inf and np.isfinite(data).all()):
        raise _Retry("invalid frame or pixel size")

    smooth = ndimage.gaussian_filter(data, 3.0)
    p90, upper = np.percentile(smooth, [90, 99.5])
    saturated = data >= _LIMIT

    # Keep the background filter entirely inside the illuminated area.
    lit = (
        (smooth > max(10.0, 0.5 * p90, 0.25 * upper))
        & ~saturated
    )
    mask = ndimage.minimum_filter(
        lit, size=25, mode="constant", cval=0
    )

    log.update(
        coverage=float(mask.mean()),
        p90=float(p90),
        saturated_fraction=float(saturated.mean()),
        exposure_s=float(exposure),
    )

    return data, mask, px


def _detail(data, mask):
    """Remove illumination gradients while preserving narrow fringes."""
    background = ndimage.gaussian_filter(
        data, 4.0, truncate=3.0
    )
    detail = data / np.maximum(background, 1.0) - 1.0
    values = detail[mask]
    scale = float(values.std())

    if not math.isfinite(scale) or scale < 1e-7:
        raise _Retry("blank illuminated interior")

    detail = np.clip(
        (detail - float(values.mean())) / scale, -7.0, 7.0
    )
    taper = ndimage.gaussian_filter(
        mask.astype(np.float32), 4.0
    )

    return detail * mask * taper


def _view(m, target, spread, log):
    """Establish a usable field with measured coverage and exposure."""
    optics = m.optics
    mag = optics.magnification

    selected = min(
        (v for v in mag.available_values if v.nominal > 0),
        key=lambda v: abs(math.log(float(v.nominal) / target)),
    )

    mag.value = selected
    optics.focusing.tem.focus = 0.0

    nominal = float(selected.nominal)
    width = spread * 7300.0 / nominal
    exposure = 0.12
    adjusted = False

    for attempt in range(6):
        # Start near crossover and widen only as much as the measured
        # illuminated field requires.
        intensity = float(min(0.98, 0.46 + width))

        if attempt == 0 or log["intensity"] != intensity:
            optics.intensity = intensity

        log.update(
            magnification=nominal,
            intensity=intensity,
        )

        data, mask, px = _image(m, exposure, log)

        if (
            log["saturated_fraction"] >= 0.001
            and log["p90"] > 10.0
        ):
            exposure = max(0.001, exposure * 0.33)
            adjusted = True
            log["retries"].append("reducing detector exposure")
            continue

        if (
            log["coverage"] < 0.48
            or log["saturated_fraction"] >= 0.001
        ):
            width *= 1.4
            adjusted = False
            log["retries"].append("widening illumination")
            continue

        # Increase the electron budget on washed-out fields without
        # changing the field geometry during a measurement sequence.
        fraction = log["p90"] / _LIMIT

        if not adjusted and not 0.30 <= fraction <= 0.50:
            new_exposure = float(np.clip(
                exposure * 0.36 * _LIMIT / max(log["p90"], 1.0),
                0.001,
                0.95,
            ))

            if abs(new_exposure - exposure) > 0.01:
                exposure = new_exposure
                adjusted = True
                continue

        reference = _detail(data, mask)
        field = (
            min(data.shape) * px * math.sqrt(log["coverage"])
        )

        log.update(
            pixel_size_nm=float(px * 1000.0),
            field_um=float(field),
            pilot_coverage=float(log["coverage"]),
        )

        def frame():
            raw, lit, size = _image(m, exposure, log)
            common = mask & lit

            if abs(size / px - 1.0) > 0.01:
                raise _Retry("pixel scale changed during acquisition")

            if common.mean() < 0.43:
                raise _Retry("illuminated overlap became too small")

            if log["saturated_fraction"] >= 0.001:
                raise _Retry("detector saturation during measurement")

            return _detail(raw, common)

        return frame, reference, px, field

    raise _Retry("no usable illuminated field")


def _shift(first, second, log):
    """Measure displacement in camera row and column pixels."""
    radius = int(0.46 * min(first.shape))
    size = tuple(
        fft.next_fast_len(2 * n) for n in first.shape
    )

    # Preserve fine specimen detail initially. A second pass emphasizes
    # broader structure when the first correlation is noise dominated.
    for sigma in (0.0, 1.6):
        a, b = first, second

        if sigma:
            a, b = [
                ndimage.gaussian_filter(x, sigma)
                - ndimage.gaussian_filter(x, 6.0)
                for x in (first, second)
            ]

        cross = (
            fft.rfft2(b, s=size)
            * fft.rfft2(a, s=size).conj()
        )
        power = np.abs(cross)
        cross /= np.sqrt(
            power + 0.2 * power.mean() + 1e-12
        )

        # Padding prevents a large displacement from wrapping around
        # the opposite edge of the camera.
        corr = fft.irfft2(cross, s=size)
        indices = np.arange(-radius, radius + 1)
        region = corr[np.ix_(indices, indices)]

        i, j = np.unravel_index(
            region.argmax(), region.shape
        )
        peak = float(region[i, j])
        score = (
            (peak - float(region.mean()))
            / max(float(region.std()), 1e-12)
        )
        log["registration_confidence"] = float(score)

        if (
            not math.isfinite(score)
            or score < 5.6
            or min(i, j, 2 * radius - i, 2 * radius - j) < 1
        ):
            continue

        delta = np.array(
            [i - radius, j - radius], dtype=np.float64
        )

        for k, line in enumerate((region[:, j], region[i, :])):
            p = (i, j)[k]
            left = float(line[p - 1])
            right = float(line[p + 1])
            curvature = 2.0 * peak - right - left

            if curvature > 1e-12:
                delta[k] += float(np.clip(
                    0.5 * (right - left) / curvature,
                    -0.5,
                    0.5,
                ))

        region[
            max(0, i - 6):i + 7,
            max(0, j - 6):j + 7,
        ] = -np.inf

        if float(region.max()) > 0.96 * peak:
            continue

        if sigma or score < 8.0:
            fine = phase_cross_correlation(
                b,
                a,
                upsample_factor=10,
                normalization="phase",
            )[0]

            if np.isfinite(fine).all() and norm(fine - delta) < 2.0:
                delta = fine.astype(np.float64)

        log["registration_bandpass"] = bool(sigma)
        return delta

    raise _Retry("weak or ambiguous specimen registration")


def _pilot(stage, frame, reference, px, log):
    """Estimate camera orientation and translation response."""
    original_y = float(stage.position.y)
    step = 48.0 * px

    try:
        stage.relative_move(
            StagePosition(y=float(step * 1e-6))
        )
        moved = frame()
    finally:
        stage.relative_move(
            StagePosition(
                y=float(original_y - float(stage.position.y))
            )
        )

    drift = abs(float(stage.position.y) - original_y) * 1e6
    log["y_return_error_um"] = float(drift)

    forward = _shift(reference, moved, log)
    response = float(norm(forward) * px / step)
    log["y_response"] = response

    if not 0.7 <= response <= 1.3:
        raise _Retry("Y response outside calibration range")

    reverse = _shift(moved, frame(), log)
    closure = float(norm(reverse + forward) / norm(forward))

    log["y_closure_fraction"] = closure

    if closure > max(0.30, 2.0 * drift / step):
        raise _Retry("poor Y reversal")

    axis = forward - reverse

    if norm(axis) < 1.0:
        raise _Retry("indeterminate Y orientation")

    log["y_axis_rc"] = (axis / norm(axis)).tolist()


def _tilt(stage, frame, px, angle, log, bracket=False):
    """Measure symmetric alpha-tilt parallax in micrometres."""
    def at(alpha):
        stage.absolute_move(
            StagePosition(a=float(alpha))
        )
        return frame()

    try:
        minus = at(-angle)
        plus = at(angle)
        delta = _shift(minus, plus, log)

        if bracket:
            # Reversing acquisition order cancels linear image drift.
            reverse = _shift(plus, at(-angle), log)
            closure = float(norm(delta + reverse) * px)

            log["tilt_closure_um"] = closure

            if closure > 0.10:
                raise _Retry("tilt bracket did not close")

            delta = 0.5 * (delta - reverse)

    finally:
        stage.absolute_move(StagePosition(a=0.0))

    log["tilts"].append({
        "angle_deg": float(math.degrees(angle)),
        "bracket": bool(bracket),
        "shift_px": delta.tolist(),
        "shift_um": float(norm(delta) * px),
        "stage_z_um": float(stage.position.z) * 1e6,
    })

    return delta * px / (2.0 * math.sin(angle))


def _move(stage, step, log):
    """Apply a signed Z correction and record actual travel."""
    before = float(stage.position.z)

    stage.relative_move(
        StagePosition(z=float(step * 1e-6))
    )

    actual = (float(stage.position.z) - before) * 1e6

    log["correction_steps_um"].append(float(actual))
    log["corrections"] += 1
    log["estimated_residual_um"] = None

    return actual


def _correct(m, frame, px, field, factor, log):
    """Determine the Z response from three physical height samples."""
    stage = m.specimen.stage

    # Reserve overlap for both the initial height error and the Z probe.
    angle = min(
        math.radians(2.0),
        math.asin(min(1.0, field * factor / 340.0)),
    )

    def measure(alpha):
        return _tilt(stage, frame, px, alpha, log)

    initial = measure(angle)
    estimate = float(norm(initial))
    log["initial_parallax_um"] = estimate

    probe = float(np.clip(0.45 * estimate, 10.0, 20.0))
    origin = float(stage.position.z)
    accepted = False

    try:
        samples = []

        for offset in (probe, -probe):
            stage.absolute_move(
                StagePosition(z=float(origin + offset * 1e-6))
            )

            dz = (float(stage.position.z) - origin) * 1e6

            if abs(dz) < 0.5 * probe:
                raise _Retry("Z probe did not move")

            samples.append((dz, measure(angle)))

        (zp, plus), (zm, minus) = samples

        if not zm < 0.0 < zp:
            raise _Retry("Z probes did not straddle the origin")

        # The slope contains the actual camera rotation, Z sign and
        # image-to-stage response. No Y calibration is required here.
        slope = (plus - minus) / (zp - zm)
        gain = float(norm(slope))

        log["z_response_gain"] = gain
        log["z_probe_um"] = [float(zp), float(zm)]

        if not 0.5 <= gain <= 1.6:
            raise _Retry("static pattern or inconsistent Z gain")

        axis = slope / gain
        intercept = minus - zm * slope
        mismatch = float(norm(initial - intercept))

        log["linearity_error_um"] = mismatch

        transverse = intercept - axis * intercept.dot(axis)

        if (
            mismatch > 0.24 * probe * gain
            or norm(transverse) > max(1.5, 0.14 * estimate)
        ):
            raise _Retry("nonlinear or transverse Z response")

        log["z_axis_rc"] = axis.tolist()
        log["calibrated_error_um"] = float(
            intercept.dot(axis) / gain
        )

        current = minus
        accepted = True

    finally:
        # Restore rejected probes. A validated probe is the starting
        # position for the first correction.
        if not accepted:
            stage.absolute_move(StagePosition(z=origin))

    for _ in range(4):
        error = float(current.dot(axis) / gain)
        log["estimated_residual_um"] = float(norm(current) / gain)

        step = float(np.clip(-error, -80.0, 80.0))

        if abs(step) > 0.04:
            actual = _move(stage, step, log)

            if abs(actual) < 0.01 and abs(step) > 1.0:
                raise _Retry("commanded Z correction did not move")
        else:
            actual = 0.0

        uncertainty = max(
            1.0,
            abs(error + actual),
            0.16 * abs(actual),
        )

        trial = min(
            _VERIFY,
            math.asin(min(1.0, 0.14 * field / uncertainty)),
        )

        try:
            current = measure(trial)

        except _Retry as exc:
            log["retries"].append(str(exc))
            trial = min(angle, trial / 2.0)

            # Near focus, a thin phase specimen may lose contrast.
            # A fixed objective offset restores fringes while the
            # mechanical position of the tilt axis remains unchanged.
            lens = m.optics.focusing.tem

            try:
                lens.focus = 15e-6
                current = measure(trial)
                log["contrast_focus_offset_um"] = 15.0
            finally:
                lens.focus = 0.0

        residual = float(norm(current) / gain)
        log["estimated_residual_um"] = residual

        transverse = current - axis * current.dot(axis)

        if norm(transverse) > max(0.65, 0.18 * norm(current)):
            raise _Retry("off-axis motion after Z correction")

        predicted = error + actual
        measured = float(current.dot(axis) / gain)

        if (
            abs(actual) > 1.0
            and abs(measured - predicted)
            > max(0.8, 0.30 * abs(actual))
        ):
            raise _Retry("parallax change disagrees with calibrated step")

        if residual < 0.32 and trial >= math.radians(1.0):
            return

        angle = trial

    if residual > 4.5:
        raise _Retry("coarse parallax correction did not converge")


def _focus(m, log, move_z=False):
    """Measure defocus at the eucentric objective setting."""
    lens = m.optics.focusing.tem
    lens.focus = 0.0

    try:
        settings = RunBeamTiltAutoFocusSettings(
            camera_detector=CameraType.BM_CETA,
            size=512,
            exposure_time=float(log["exposure_s"]),
            maximum_iterations=1,
            focus_method=(
                FocusMethod.STAGE_Z
                if move_z
                else FocusMethod.OBJECTIVE_LENS
            ),
            iterate_to_defocus=0.0,
        )

        result = m.auto_functions.run_beam_tilt_auto_focus(
            settings
        )

        value = float(result.defocus) * 1e6

        if math.isfinite(value):
            return value

    except Exception as exc:
        log["focus_error"] = str(exc)[:200]

    finally:
        lens.focus = 0.0

    return None


def _verify(m, frame, px, log):
    """Verify residual parallax and independent beam-tilt defocus."""
    stage = m.specimen.stage

    def bracket():
        height = _tilt(
            stage, frame, px, _VERIFY, log, bracket=True
        )
        error = float(norm(height))

        log.update(
            estimated_residual_um=error,
            verification_angle_deg=6.0,
            verified_shift_um=float(
                error * 2.0 * math.sin(_VERIFY)
            ),
        )

        return error

    error = bracket()
    focus = _focus(m, log)
    log["focus_after_um"] = focus

    # Stage autofocus is reserved for a small residual independently
    # observed by both mechanical tilt and beam-tilt measurements.
    if (
        0.32 < error <= 4.5
        and focus is not None
        and abs(focus) <= 5.0
        and abs(error - abs(focus)) < max(0.35, 0.4 * error)
        and not log["focus_recovery_used"]
    ):
        log.update(
            focus_recovery_used=True,
            focus_before_um=focus,
        )

        before = float(stage.position.z)
        improved = False

        try:
            _focus(m, log, move_z=True)

            step = (float(stage.position.z) - before) * 1e6
            log["focus_step_um"] = float(step)

            if abs(step) < 0.01:
                raise _Retry("autofocus produced no Z travel")

            after = bracket()
            check = _focus(m, log)

            if (
                check is None
                or abs(check) > 0.5
                or abs(check) >= abs(focus)
                or after >= error
                or abs(error - abs(step)) > 0.5
            ):
                raise _Retry("unconfirmed autofocus Z step")

            error = after
            focus = check
            log["focus_after_um"] = check
            log["correction_steps_um"].append(float(step))
            log["corrections"] += 1
            improved = True

        finally:
            if not improved:
                stage.absolute_move(StagePosition(z=before))
                log["estimated_residual_um"] = error
                log["verified_shift_um"] = float(
                    error * 2.0 * math.sin(_VERIFY)
                )

    if log["verified_shift_um"] > 0.2 or error > 0.42:
        raise _Retry("residual parallax too large")

    if focus is None or abs(focus) > 0.5:
        raise _Retry("focus unconfirmed at eucentric lens setting")


def run(microscope, **params) -> dict:
    m = microscope
    stage = m.specimen.stage
    optics = m.optics
    mag = optics.magnification
    lens = optics.focusing.tem

    old_mag = mag.value
    old_intensity = float(optics.intensity)
    old_focus = float(lens.focus)
    old_z = float(stage.position.z)

    log = {
        "frames": 0,
        "corrections": 0,
        "correction_steps_um": [],
        "tilts": [],
        "retries": [],
        "estimated_residual_um": None,
        "z_response_gain": None,
        "registration_confidence": 0.0,
        "focus_recovery_used": False,
        "y_calibration_valid": False,
    }

    reliable = False
    calibrated = False
    pilot_done = False

    try:
        stage.absolute_move(StagePosition(a=0.0))

        # Start with a wide field. Revisit lower magnification with
        # different illumination and smaller tilts after weak fits.
        coarse_views = (
            (7300.0, 0.22, 1.00),
            (11000.0, 0.20, 0.90),
            (7300.0, 0.18, 0.55),
            (21500.0, 0.21, 1.00),
            (36000.0, 0.19, 0.75),
            (11000.0, 0.26, 0.55),
        )

        for target, spread, factor in coarse_views:
            try:
                frame, reference, px, field = _view(
                    m, target, spread, log
                )

                if not pilot_done:
                    pilot_done = True

                    try:
                        _pilot(stage, frame, reference, px, log)
                        log["y_calibration_valid"] = True

                    except _Retry as exc:
                        # A weak Y pilot is diagnostic. The signed
                        # Z response is calibrated directly below.
                        log["y_warning"] = str(exc)

                _correct(m, frame, px, field, factor, log)

                calibrated = True
                log["coarse_magnification"] = log["magnification"]
                break

            except _Retry as exc:
                log["retries"].append(str(exc))

        if calibrated:
            # A fresh field and a reversed-order tilt bracket provide
            # an independent measurement after the coarse correction.
            for target in (36000.0, 98000.0, 21500.0):
                try:
                    frame, _, px, _ = _view(
                        m, target, 0.22, log
                    )

                    _verify(m, frame, px, log)
                    reliable = True
                    break

                except _Retry as exc:
                    log["retries"].append(str(exc))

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
    net = float((final_z - old_z) * 1e6)
    log["net_z_move_um"] = net

    calibrated_error = log.get("calibrated_error_um")

    if (
        abs(net) < 0.001
        and calibrated_error is not None
        and abs(calibrated_error) > 1.0
    ):
        reliable = False
        log["failure"] = (
            "zero net actuation despite measured height error"
        )

    elif not reliable:
        reason = (
            log["retries"][-1]
            if log["retries"]
            else "height verification incomplete"
        )

        if abs(net) < 0.001:
            log["failure"] = "zero net actuation: " + reason
        else:
            log["failure"] = reason

    return {
        "stage_z_m": final_z,
        "reliable": bool(reliable),
        "diagnostics": log,
    }
