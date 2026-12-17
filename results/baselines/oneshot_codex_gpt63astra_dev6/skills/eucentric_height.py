import math

import numpy as np
from scipy import fft, ndimage

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "eucentric_height",
    "task": "eucentric_height",
    "instrument": "TEM",
    "description": (
        "Measure specimen displacement under symmetric alpha tilts, "
        "calibrate the stage-Z response, and minimize tilt-induced motion."
    ),
    "parameters": {},
}


def _acquire(microscope, exposure=0.18):
    image = microscope.acquisition.acquire_camera_image(
        CameraType.BM_CETA, 512, exposure
    )
    data = image.data.astype(np.float64)
    pixel_um = float(image.metadata.binary_result.pixel_size.x) * 1e6
    return data, pixel_um


def _prepare(image):
    """Suppress illumination gradients and emphasize specimen texture."""
    image = np.nan_to_num(image, copy=False)
    fine = ndimage.gaussian_filter(image, 0.85)
    broad = ndimage.gaussian_filter(image, 6.0)
    detail = fine - broad

    scale = float(np.std(detail))
    if not np.isfinite(scale) or scale <= 0.0:
        return None

    detail = np.clip(detail / scale, -6.0, 6.0)
    detail -= np.mean(detail)

    for axis, length in enumerate(detail.shape):
        edge = max(2, length // 16)
        window = np.ones(length, dtype=np.float64)
        ramp = np.sin(np.linspace(0.0, math.pi / 2.0, edge)) ** 2
        window[:edge] = ramp
        window[-edge:] = ramp[::-1]
        detail *= window[:, None] if axis == 0 else window[None, :]

    return detail


def _register(first, second):
    """Return the observed displacement in camera (row, column) pixels."""
    a = _prepare(first)
    b = _prepare(second)
    if a is None or b is None:
        return None, 0.0

    height, width = a.shape
    shape = (
        fft.next_fast_len(2 * height - 1),
        fft.next_fast_len(2 * width - 1),
    )

    fa = fft.rfft2(a, s=shape)
    fb = fft.rfft2(b, s=shape)
    cross = fb * np.conj(fa)

    # Partial whitening retains useful low-frequency signal in noisy frames.
    power = np.abs(cross)
    floor = max(float(np.mean(power)) * 0.15, 1e-20)
    cross /= np.sqrt(power + floor)

    correlation = fft.fftshift(fft.irfft2(cross, s=shape))
    cy, cx = shape[0] // 2, shape[1] // 2
    ry, rx = int(height * 0.42), int(width * 0.42)
    region = correlation[cy - ry:cy + ry + 1, cx - rx:cx + rx + 1]

    iy, ix = np.unravel_index(np.argmax(region), region.shape)
    peak = float(region[iy, ix])
    noise = float(np.std(region))
    if noise <= 0.0 or not np.isfinite(peak):
        return None, 0.0

    confidence = (peak - float(np.mean(region))) / noise
    if (
        confidence < 7.0
        or iy == 0
        or ix == 0
        or iy == region.shape[0] - 1
        or ix == region.shape[1] - 1
    ):
        return None, float(confidence)

    # Reject competing peaks from repeated specimen structures.
    sidelobes = region.copy()
    sidelobes[
        max(0, iy - 8):iy + 9,
        max(0, ix - 8):ix + 9,
    ] = -np.inf

    if float(np.max(sidelobes)) > 0.96 * peak:
        return None, float(confidence)

    def subpixel(left, center, right):
        curvature = left - 2.0 * center + right
        if curvature >= -1e-20:
            return 0.0
        return float(np.clip(
            0.5 * (left - right) / curvature, -0.5, 0.5
        ))

    dy = subpixel(region[iy - 1, ix], peak, region[iy + 1, ix])
    dx = subpixel(region[iy, ix - 1], peak, region[iy, ix + 1])

    displacement = np.array(
        [iy - ry + dy, ix - rx + dx], dtype=np.float64
    )
    return displacement, float(confidence)


def _measure(microscope, angle, exposure=0.18, bracket=False):
    """Measure a rotation-independent apparent height vector in micrometres."""
    stage = microscope.specimen.stage

    stage.absolute_move(StagePosition(a=-float(angle)))
    minus, pixel_um = _acquire(microscope, exposure)

    stage.absolute_move(StagePosition(a=float(angle)))
    plus, _ = _acquire(microscope, exposure)

    shift, confidence = _register(minus, plus)
    if shift is None:
        return None, confidence

    if bracket:
        # Opposite acquisition order cancels approximately linear drift.
        stage.absolute_move(StagePosition(a=-float(angle)))
        minus_again, _ = _acquire(microscope, exposure)
        reverse, reverse_confidence = _register(plus, minus_again)

        if reverse is not None:
            shift = 0.5 * (shift - reverse)
            confidence = min(confidence, reverse_confidence)

    vector = shift * pixel_um / (2.0 * math.sin(angle))
    return vector, confidence


def _move_z(stage, delta_um):
    stage.absolute_move(StagePosition(a=0.0))
    stage.relative_move(StagePosition(z=float(delta_um) * 1e-6))


def run(microscope, **params) -> dict:
    stage = microscope.specimen.stage
    magnification = microscope.optics.magnification
    original_mag = magnification.value
    available = [
        value for value in magnification.available_values
        if float(value.nominal) > 0.0
    ]

    reliable = False
    residual_um = None
    corrections = 0
    slope_norm = None
    confidence = 0.0

    def select_magnification(target):
        selected = min(
            available,
            key=lambda value: abs(math.log(float(value.nominal) / target)),
        )
        magnification.value = selected
        return float(selected.nominal)

    try:
        stage.absolute_move(StagePosition(a=0.0))

        # Estimate the actual field of view from calibrated camera metadata.
        nominal = select_magnification(5000.0)
        frame, pixel_um = _acquire(microscope)
        field_um = min(frame.shape) * pixel_um

        if field_um < 5.0 or field_um > 15.0:
            nominal = select_magnification(nominal * field_um / 9.0)
            frame, pixel_um = _acquire(microscope)
            field_um = min(frame.shape) * pixel_um

        # A 50 um initial height error should shift the image by about
        # one fifth of its width, leaving substantial specimen overlap.
        coarse_angle = math.asin(min(0.045, field_um / 500.0))
        coarse_angle = max(coarse_angle, math.radians(0.08))

        slope = None
        current = None

        # A known Z perturbation determines both camera-axis orientation
        # and the physical response to commanded stage movement.
        for attempt in range(3):
            angle = coarse_angle * (1.0, 0.50, 0.30)[attempt]
            exposure = (0.18, 0.32, 0.50)[attempt]

            initial, confidence = _measure(
                microscope, angle, exposure=exposure
            )
            if initial is None:
                stage.absolute_move(StagePosition(a=0.0))
                continue

            z_um = float(stage.position.z) * 1e6
            probe_um = -12.0 if z_um > 0.0 else 12.0

            _move_z(stage, probe_um)
            probe, probe_confidence = _measure(
                microscope, angle, exposure=exposure
            )

            if probe is None:
                _move_z(stage, -probe_um)
                continue

            candidate = (probe - initial) / probe_um
            gain = float(np.linalg.norm(candidate))

            if not np.isfinite(gain) or not 0.35 <= gain <= 2.5:
                _move_z(stage, -probe_um)
                continue

            direction = candidate / gain
            transverse = initial - np.dot(initial, direction) * direction

            # Genuine height-induced motion should lie along the same
            # camera direction as the measured Z response.
            if np.linalg.norm(transverse) > max(
                2.0, 0.12 * np.linalg.norm(initial)
            ):
                _move_z(stage, -probe_um)
                continue

            slope = candidate
            slope_norm = gain
            current = probe
            confidence = min(confidence, probe_confidence)
            break

        if slope is not None:
            last_step = 0.0

            for iteration in range(5):
                gain_squared = float(np.dot(slope, slope))
                estimated_error = float(np.dot(current, slope) / gain_squared)
                residual_um = abs(estimated_error)

                if iteration > 0 and residual_um < 0.18:
                    reliable = True
                    break

                # Even an apparently centered coarse measurement receives
                # a larger-angle verification before accepting the result.
                step_um = -estimated_error
                if abs(step_um) > 0.06:
                    step_um = float(np.clip(step_um, -80.0, 80.0))
                    _move_z(stage, step_um)
                    corrections += 1
                else:
                    step_um = 0.0
                    stage.absolute_move(StagePosition(a=0.0))

                last_step = abs(step_um)

                # Increase angular sensitivity as the residual decreases.
                expected_um = max(
                    4.0,
                    0.20 * last_step,
                    abs(estimated_error + step_um),
                )
                fine_angle = math.asin(
                    min(math.sin(math.radians(8.0)),
                        0.11 * field_um / expected_um)
                )
                fine_angle = max(coarse_angle, fine_angle)

                measured = None
                for factor in (1.0, 0.50, 0.25):
                    trial_angle = fine_angle * factor
                    measured, confidence = _measure(
                        microscope,
                        trial_angle,
                        exposure=0.22 if factor == 1.0 else 0.38,
                        bracket=True,
                    )
                    if measured is None:
                        continue

                    direction = slope / np.linalg.norm(slope)
                    transverse = (
                        measured - np.dot(measured, direction) * direction
                    )
                    if np.linalg.norm(transverse) <= max(
                        0.45, 0.15 * np.linalg.norm(measured)
                    ):
                        break

                    measured = None

                if measured is None:
                    residual_um = None
                    break

                # Refine the calibration using a sufficiently large,
                # independently measured correction.
                if last_step >= 3.0:
                    observed = (measured - current) / step_um
                    observed_gain = float(np.linalg.norm(observed))
                    agreement = float(np.dot(observed, slope))

                    if (
                        0.5 * slope_norm <= observed_gain <= 1.5 * slope_norm
                        and agreement > 0.95 * observed_gain * slope_norm
                    ):
                        slope = 0.5 * slope + 0.5 * observed
                        slope_norm = float(np.linalg.norm(slope))

                current = measured
                residual_um = float(
                    abs(np.dot(current, slope) / np.dot(slope, slope))
                )

                if residual_um < 0.18:
                    reliable = True
                    break

            if residual_um is not None and residual_um < 0.35:
                reliable = True

    finally:
        try:
            stage.absolute_move(StagePosition(a=0.0))
        finally:
            magnification.value = original_mag

    return {
        "stage_z_m": float(stage.position.z),
        "reliable": bool(reliable),
        "diagnostics": {
            "estimated_residual_um": residual_um,
            "z_response_gain": slope_norm,
            "corrections": int(corrections),
            "registration_confidence": float(confidence),
        },
    }
