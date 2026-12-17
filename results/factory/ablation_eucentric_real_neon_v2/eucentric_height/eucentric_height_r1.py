"""Determine eucentric height from calibrated specimen parallax.

A stationary illumination envelope can produce a strong correlation peak.
Require illuminated specimen texture, a measured response to stage Z, and
independent verification before accepting the height.

Verification: synthetic image and stage-response tests passed, including
saturated, underfilled, blank, stationary and moving-envelope controls.
Not checked: live microscope and supplied development-seed replay.
"""

import math

import numpy as np
from scipy import fft, ndimage

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition


SKILL = {
    "name": "eucentric_height",
    "task": "eucentric_height",
    "instrument": "TEM",
    "description": (
        "Establish illuminated specimen contrast, calibrate stage-Z response "
        "from symmetric alpha tilts, and verify corrected eucentric height."
    ),
    "parameters": {},
}


def _frame(microscope, exposure):
    """Acquire a frame and isolate texture inside the illuminated field."""
    image = microscope.acquisition.acquire_camera_image(
        CameraType.BM_CETA, 512, float(exposure)
    )
    pixel_um = float(image.metadata.binary_result.pixel_size.x) * 1e6
    data = np.maximum(np.nan_to_num(image.data.astype(np.float64)), 0.0)

    # Use a high percentile after smoothing so even a very small, bright
    # spot cannot make the surrounding detector noise look illuminated.
    background = ndimage.gaussian_filter(data, 4.0)
    bright = float(np.percentile(background, 99.9))
    mask = background > max(1.0, 0.15 * bright)
    lit = float(mask.mean())

    if lit > 0.0:
        center = (
            np.array(ndimage.center_of_mass(mask))
            - (np.array(data.shape) - 1.0) / 2.0
        )
    else:
        center = np.zeros(2)

    # Conservative BM-Ceta full-well threshold in detector counts.
    saturated = float(np.mean(data >= 239000.0))
    peak = float(np.percentile(data, 99.9))

    info = {
        "lit_fraction": lit,
        "saturated_fraction": saturated,
        "p999": peak,
        "centroid_offset_px": center.tolist(),
        "pixel_um": pixel_um,
        "exposure_s": float(exposure),
        "ellipticity": [0.0, 0.0],
    }

    if 0.005 < lit < 0.90:
        y, x = np.nonzero(mask)
        covariance = np.cov(y, x)
        yy = covariance[0, 0]
        xy = covariance[0, 1]
        xx = covariance[1, 1]
        total = max(float(xx + yy), 1e-12)
        info["ellipticity"] = [
            float((xx - yy) / total),
            float(2.0 * xy / total),
        ]

    # Keep the illumination boundary outside the registration crop and
    # outside the support of its background filter.
    interior = mask[40:-40, 40:-40]
    if (
        lit < 0.90
        or float(interior.mean()) < 0.998
        or saturated > 0.0
        or peak >= 167000.0
        or not 0.0 < pixel_um < math.inf
    ):
        return None, info

    fine = ndimage.gaussian_filter(data, 1.0)
    detail = (fine - background) / np.maximum(background, 0.2 * bright)
    detail = detail[56:-56, 56:-56]

    scale = float(detail.std())
    if not np.isfinite(scale) or scale <= 1e-7:
        return None, info

    detail = np.clip((detail - detail.mean()) / scale, -5.0, 5.0)
    return detail, info


def _balance(microscope, exposure, info, stig=False):
    """Calibrate a local two-axis beam correction from measured images."""
    optics = microscope.optics

    if stig:
        base = optics.stigmators.condenser_stigmator
        step = 0.12
        limit = 0.45
    else:
        base = optics.deflectors.beam_shift
        step = 32.0 * info["pixel_um"] * 1e-6
        limit = 5.0 * step

    def set_delta(delta):
        x = float(base.x + delta[0])
        y = float(base.y + delta[1])

        if stig:
            x = float(np.clip(x, -0.99, 0.99))
            y = float(np.clip(y, -0.99, 0.99))
            optics.stigmators.condenser_stigmator = Point(x, y)
        else:
            optics.deflectors.beam_shift = Point(x, y)

    def error(frame_info):
        key = "ellipticity" if stig else "centroid_offset_px"
        return np.asarray(frame_info[key], dtype=np.float64)

    original_error = error(info)
    columns = []

    try:
        for delta in np.eye(2) * step:
            set_delta(delta)
            _, measured = _frame(microscope, exposure)

            # Once the beam overfills the frame its full boundary is
            # unavailable for estimating a centroid or ellipse response.
            if not 0.005 < measured["lit_fraction"] < 0.90:
                return

            columns.append(error(measured) - original_error)
    finally:
        set_delta((0.0, 0.0))

    response = np.column_stack(columns)
    if not np.all(np.isfinite(response)):
        return
    if np.linalg.cond(response) >= 12.0:
        return

    correction = np.linalg.solve(response, -original_error) * step
    correction *= min(
        1.0, limit / max(float(np.linalg.norm(correction)), 1e-15)
    )
    set_delta(correction)

    _, measured = _frame(microscope, exposure)
    if measured["lit_fraction"] < 0.90 and (
        measured["lit_fraction"] < 0.7 * info["lit_fraction"]
        or np.linalg.norm(error(measured)) >= np.linalg.norm(original_error)
    ):
        set_delta((0.0, 0.0))


def _pilot(microscope, target, intensity, diagnostics):
    """Find an unsaturated, illuminated field with repeatable specimen detail."""
    optics = microscope.optics
    stage = microscope.specimen.stage
    stage.absolute_move(StagePosition(a=0.0))

    magnification = optics.magnification
    available = [
        value for value in magnification.available_values
        if float(value.nominal) > 0.0
    ]
    selected = min(
        available,
        key=lambda value: abs(math.log(float(value.nominal) / target)),
    )
    magnification.value = selected

    # Move away from the condenser crossover before acquiring the pilot.
    optics.intensity = float(intensity)
    exposure = 0.06
    adjusted = set()

    diagnostics.update({
        "texture_score": 0.0,
        "intensity": float(intensity),
        "magnification": float(selected.nominal),
    })

    for _ in range(7):
        first, info = _frame(microscope, exposure)
        diagnostics.update(info)
        lit = info["lit_fraction"]
        peak = info["p999"]

        if lit < 0.90:
            # A tiny spot needs more spread or a smaller specimen field.
            # Estimate shape and position only from a measurable boundary.
            if 0.04 < lit < 0.88 and intensity >= 0.96:
                if (
                    "center" not in adjusted
                    and np.linalg.norm(info["centroid_offset_px"]) > 14.0
                ):
                    _balance(microscope, exposure, info, stig=False)
                    adjusted.add("center")
                    continue

                if (
                    "stig" not in adjusted
                    and np.linalg.norm(info["ellipticity"]) > 0.25
                    and lit < 0.58
                ):
                    _balance(microscope, exposure, info, stig=True)
                    adjusted.add("stig")
                    continue

            return None

        if peak >= 167000.0 or info["saturated_fraction"] > 0.0:
            if exposure <= 0.001:
                return None

            exposure = max(
                0.001,
                exposure * min(0.5, 85000.0 / max(peak, 1.0)),
            )
            continue

        if peak < 18000.0 and exposure < 0.4:
            exposure = min(0.4, exposure * 30000.0 / max(peak, 1.0))
            continue

        if first is None:
            return None

        # The repeat-frame difference estimates camera noise. The shared
        # band-pass signal estimates reproducible spatial information.
        second, repeat_info = _frame(microscope, exposure)
        if second is None:
            diagnostics.update(repeat_info)
            return None

        shared = float(np.mean(first * second))
        noise = float(0.5 * np.mean((first - second) ** 2))
        score = shared / max(noise, 1e-8)
        diagnostics["texture_score"] = float(score)

        if score > 0.045:
            return second, float(exposure), float(info["pixel_um"])

        if exposure >= 0.4:
            return None

        exposure = 0.4

    return None


def _register(first, second):
    """Return subpixel specimen displacement in camera row and column pixels."""
    if first is None or second is None:
        return None, 0.0

    height, width = first.shape

    def window(length):
        w = np.ones(length, dtype=np.float64)
        edge = min(24, length // 8)
        ramp = np.sin(np.linspace(0.0, math.pi / 2.0, edge)) ** 2
        w[:edge] = ramp
        w[-edge:] = ramp[::-1]
        return w

    taper = window(height)[:, None] * window(width)[None, :]
    shape = (
        fft.next_fast_len(2 * height),
        fft.next_fast_len(2 * width),
    )

    fa = fft.rfft2(first * taper, s=shape)
    fb = fft.rfft2(second * taper, s=shape)
    cross = fb * np.conj(fa)
    power = np.abs(cross)
    cross /= np.sqrt(power + 0.15 * power.mean() + 1e-15)

    correlation = fft.fftshift(fft.irfft2(cross, s=shape))
    cy, cx = shape[0] // 2, shape[1] // 2
    ry, rx = int(0.42 * height), int(0.42 * width)
    region = correlation[cy - ry:cy + ry + 1, cx - rx:cx + rx + 1]

    iy, ix = np.unravel_index(region.argmax(), region.shape)
    peak = float(region[iy, ix])
    confidence = float(
        (peak - region.mean()) / max(float(region.std()), 1e-12)
    )

    if (
        not np.isfinite(confidence)
        or confidence < 7.0
        or min(iy, ix, 2 * ry - iy, 2 * rx - ix) < 1
    ):
        return None, confidence

    def offset(left, right):
        curvature = 2.0 * peak - left - right
        return float(np.clip(
            0.5 * (right - left) / max(curvature, 1e-12),
            -0.5,
            0.5,
        ))

    displacement = np.array([
        iy - ry + offset(region[iy - 1, ix], region[iy + 1, ix]),
        ix - rx + offset(region[iy, ix - 1], region[iy, ix + 1]),
    ], dtype=np.float64)

    # Reject ambiguous translations from repeated specimen structures.
    region[
        max(0, iy - 8):iy + 9,
        max(0, ix - 8):ix + 9,
    ] = -np.inf

    if float(region.max()) > 0.96 * peak:
        return None, confidence

    return displacement, confidence


def _measure(microscope, angle, exposure, pixel_um, diagnostics, bracket=False):
    """Measure apparent height as a rotation-independent camera vector."""
    stage = microscope.specimen.stage
    centers = []

    def take(tilt):
        stage.absolute_move(StagePosition(a=float(tilt)))
        detail, info = _frame(microscope, exposure)

        if detail is None or abs(info["pixel_um"] / pixel_um - 1.0) > 0.01:
            diagnostics.update(info)
            return None

        centers.append(np.array(info["centroid_offset_px"]))
        return detail

    minus = take(-angle)
    if minus is None:
        return None

    plus = take(angle)
    shift, confidence = _register(minus, plus)
    diagnostics["registration_confidence"] = float(confidence)

    if shift is None:
        return None

    if bracket:
        # A minus/plus/minus sequence cancels approximately linear drift.
        minus_again = take(-angle)
        reverse, reverse_confidence = _register(plus, minus_again)
        diagnostics["registration_confidence"] = float(
            min(confidence, reverse_confidence)
        )

        if reverse is None or np.linalg.norm(shift + reverse) > 6.0:
            return None

        shift = 0.5 * (shift - reverse)
    else:
        diagnostics["beam_motion_px"] = (centers[1] - centers[0]).tolist()

    return shift * pixel_um / (2.0 * math.sin(angle))


def _move_z(stage, delta_um):
    stage.absolute_move(StagePosition(a=0.0))
    stage.relative_move(StagePosition(z=float(delta_um) * 1e-6))


def _wobble(microscope, reference, exposure, pixel_um):
    """Measure image displacement under a small, reversible beam tilt."""
    deflectors = microscope.optics.deflectors
    original = getattr(deflectors, "beam_tilt", None)

    if original is None or reference is None:
        return None

    try:
        deflectors.beam_tilt = Point(
            float(original.x + 0.004),
            float(original.y),
        )
        tilted, _ = _frame(microscope, exposure)
    finally:
        deflectors.beam_tilt = original

    shift, _ = _register(reference, tilted)
    if shift is None:
        return None

    return float(np.linalg.norm(shift) * pixel_um)


def _align(microscope, pilot, probe_um, divisor, diagnostics):
    """Calibrate signed parallax response and correct the stage height."""
    stage = microscope.specimen.stage
    reference, exposure, pixel_um = pilot
    field_um = min(reference.shape) * pixel_um

    # Tens of micrometres of initial error would remove all overlap at
    # large tilts. Select the first baseline from the measured usable field.
    coarse_angle = math.asin(min(0.055, field_um / divisor))

    before = _wobble(microscope, reference, exposure, pixel_um)
    diagnostics["initial_wobble_um"] = before

    first = _measure(
        microscope, coarse_angle, exposure, pixel_um, diagnostics
    )
    if first is None:
        diagnostics["reason"] = "poor_registration"
        return False

    initial_beam = np.array(diagnostics["beam_motion_px"])
    stage.absolute_move(StagePosition(a=0.0))
    original_z = float(stage.position.z)

    if original_z > 0.0:
        probe_um = -probe_um

    valid = False

    try:
        stage.relative_move(StagePosition(z=float(probe_um) * 1e-6))
        second = _measure(
            microscope, coarse_angle, exposure, pixel_um, diagnostics
        )

        if second is None:
            diagnostics["reason"] = "poor_registration"
            return False

        slope = (second - first) / probe_um
        gain = float(np.linalg.norm(slope))
        diagnostics["z_response_gain"] = gain
        diagnostics["probe_um"] = float(probe_um)

        # A real specimen must respond to the Z perturbation independently
        # of any change in the illumination envelope.
        signal = (
            (second - first) * (2.0 * math.sin(coarse_angle) / pixel_um)
        )
        envelope = np.array(diagnostics["beam_motion_px"]) - initial_beam

        diagnostics["probe_response_px"] = float(np.linalg.norm(signal))
        diagnostics["probe_beam_response_px"] = float(np.linalg.norm(envelope))

        if (
            np.linalg.norm(signal) < 2.0
            or np.linalg.norm(signal - envelope) < 1.5
        ):
            diagnostics["reason"] = "no_specimen_signal"
            return False

        if not np.isfinite(gain) or not 0.35 <= gain <= 2.5:
            diagnostics["reason"] = "bad_z_response"
            return False

        axis = slope / gain
        transverse = first - np.dot(first, axis) * axis

        if np.linalg.norm(transverse) > max(
            1.5, 0.10 * np.linalg.norm(first)
        ):
            diagnostics["reason"] = "inconsistent_axis"
            return False

        valid = True

    finally:
        # Never leave a rejected calibration probe applied.
        if not valid:
            stage.absolute_move(StagePosition(a=0.0))
            stage.absolute_move(StagePosition(z=original_z))

    # The successful probe already moved Z. Correct from its measured
    # endpoint, avoiding an unnecessary reversal and its backlash.
    current = second

    for _ in range(4):
        error_um = float(np.dot(current, axis) / gain)
        step_um = float(np.clip(-error_um, -70.0, 70.0))

        if abs(step_um) > 0.06:
            _move_z(stage, step_um)
            diagnostics["corrections"] += 1

        diagnostics["estimated_residual_um"] = None
        diagnostics["reason"] = "unverified_residual"

        # Increase angular sensitivity while retaining enough overlap
        # to recover from a scale error in the first correction.
        fine_angle = math.asin(min(
            math.sin(math.radians(8.0)),
            0.12 * field_um / max(1.0, 0.08 * abs(step_um)),
        ))

        for trial_angle in (fine_angle, 0.5 * fine_angle, coarse_angle):
            measured = _measure(
                microscope,
                trial_angle,
                exposure,
                pixel_um,
                diagnostics,
                bracket=True,
            )

            if measured is None:
                continue

            transverse = measured - np.dot(measured, axis) * axis
            if np.linalg.norm(transverse) <= max(
                0.25, 0.15 * np.linalg.norm(measured)
            ):
                break
        else:
            return False

        current = measured
        residual_um = float(np.linalg.norm(measured) / gain)
        shift_um = float(
            np.linalg.norm(measured) * 2.0 * math.sin(trial_angle)
        )

        diagnostics.update({
            "estimated_residual_um": residual_um,
            "residual_shift_um": shift_um,
            "verification_deg": float(math.degrees(trial_angle)),
        })

        if residual_um > 0.18 or shift_um > 0.2:
            continue

        stage.absolute_move(StagePosition(a=0.0))
        final_reference, _ = _frame(microscope, exposure)
        after = _wobble(
            microscope, final_reference, exposure, pixel_um
        )
        diagnostics["final_wobble_um"] = after

        focus_confirmed = (
            before is not None
            and after is not None
            and before >= 2.0 * pixel_um
            and after <= 0.5 * before
        )
        diagnostics["focus_confirmed"] = bool(focus_confirmed)

        if trial_angle < math.radians(5.0) or not focus_confirmed:
            # Weak beam-tilt sensitivity cannot confirm focus. Independently
            # verify the residual with another high-angle tilt baseline.
            check_angle = math.radians(
                8.0 if trial_angle < math.radians(6.0) else 5.0
            )
            other = _measure(
                microscope,
                check_angle,
                exposure,
                pixel_um,
                diagnostics,
                bracket=True,
            )

            if other is None:
                return False

            other_residual = float(np.linalg.norm(other) / gain)
            other_shift = float(
                np.linalg.norm(other) * 2.0 * math.sin(check_angle)
            )

            if other_residual > 0.25 or other_shift > 0.2:
                return False

            diagnostics["verification_deg"] = float(
                math.degrees(check_angle)
            )
            diagnostics["estimated_residual_um"] = max(
                residual_um, other_residual
            )
            diagnostics["residual_shift_um"] = max(
                shift_um, other_shift
            )
            diagnostics["verification_method"] = "two_tilt_baselines"
        else:
            diagnostics["verification_method"] = "tilt_and_beam_wobble"

        diagnostics["reason"] = "verified"
        return True

    return False


def run(microscope, **params) -> dict:
    stage = microscope.specimen.stage
    optics = microscope.optics

    original_mag = optics.magnification.value
    original_intensity = optics.intensity
    original_shift = optics.deflectors.beam_shift
    original_stig = optics.stigmators.condenser_stigmator

    diagnostics = {
        "reason": "no_specimen_signal",
        "estimated_residual_um": None,
        "z_response_gain": None,
        "corrections": 0,
        "registration_confidence": 0.0,
        "lit_fraction": 0.0,
        "saturated_fraction": 0.0,
        "texture_score": 0.0,
        "attempts": 0,
    }
    reliable = False

    # Each retry changes illumination or specimen field as well as the
    # physical calibration baseline. The last setting explores the other
    # side of the condenser crossover.
    settings = (
        (7300.0, 0.85, 12.0, 440.0),
        (14500.0, 0.98, 18.0, 550.0),
        (24000.0, 0.68, 20.0, 440.0),
        (28000.0, 0.98, 22.0, 640.0),
        (13000.0, 0.12, 16.0, 490.0),
    )

    try:
        for attempt, (target, spread, probe, divisor) in enumerate(
            settings, start=1
        ):
            diagnostics["attempts"] = attempt

            pilot = _pilot(microscope, target, spread, diagnostics)
            if pilot is None:
                continue

            if _align(microscope, pilot, probe, divisor, diagnostics):
                reliable = True
                break

    finally:
        try:
            stage.absolute_move(StagePosition(a=0.0))
        finally:
            try:
                optics.stigmators.condenser_stigmator = original_stig
                optics.deflectors.beam_shift = original_shift
            finally:
                try:
                    optics.magnification.value = original_mag
                finally:
                    optics.intensity = original_intensity

    return {
        "stage_z_m": float(stage.position.z),
        "reliable": bool(reliable),
        "diagnostics": diagnostics,
    }
