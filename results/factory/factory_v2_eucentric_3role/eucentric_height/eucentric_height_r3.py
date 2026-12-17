import math
import time

import numpy as np
from numpy.linalg import norm
from scipy import fft, ndimage as ndi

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
        "Calibrate signed Z motion from specimen parallax, refine the "
        "response with measured stage travel, and independently verify "
        "height using six-degree tilt brackets and beam-tilt defocus."
    ),
    "parameters": {},
}


class _Retry(Exception):
    """Measurement requires different imaging conditions."""


class _Budget(Exception):
    """The acquisition or elapsed-time budget is exhausted."""


_VERIFY = math.radians(6.0)
_LIMIT = 239000.0


class _Session:
    def __init__(self, m):
        self.start = time.monotonic()
        self.m = m
        self.stage = m.specimen.stage
        self.lens = m.optics.focusing.tem
        self.coarse = True
        self.log = {
            "frames": 0,
            "focus_calls": 0,
            "tilts": [],
            "retries": [],
            "correction_steps_um": [],
            "checks": [],
            "estimated_residual_um": None,
            "z_response_gain": None,
        }

    def reserve(self, frames=1, seconds=0.0):
        elapsed = time.monotonic() - self.start
        deadline = 25.0 if self.coarse else 45.0

        if elapsed + seconds >= deadline:
            raise _Budget(
                "coarse time limit" if self.coarse else "total time limit"
            )

        # Account for two exposures per single-iteration beam-tilt call.
        used = self.log["frames"] + 2 * self.log["focus_calls"]

        if used + frames > 30:
            raise _Budget("frame limit")

    def image(self):
        """Acquire a frame and isolate the illuminated specimen interior."""
        self.reserve()
        self.log["frames"] += 1

        img = self.m.acquisition.acquire_camera_image(
            CameraType.BM_CETA,
            512,
            float(self.exposure),
        )

        px = float(img.metadata.binary_result.pixel_size.x) * 1e6
        data = np.asarray(img.data, dtype=np.float32)

        if not (0.0 < px < math.inf and np.isfinite(data).all()):
            raise _Retry("invalid detector data or pixel scale")

        smooth = ndi.gaussian_filter(data, 3.0)
        p90, high = np.percentile(smooth, [90, 99.5])
        clipped = data >= _LIMIT

        lit = (
            (smooth > max(10.0, 0.5 * p90, 0.25 * high))
            & ~clipped
        )

        # Exclude the stationary beam edge and keep the entire background
        # filter kernel inside the illuminated portion of the detector.
        mask = ndi.minimum_filter(
            lit,
            size=25,
            mode="constant",
            cval=0,
        )

        self.log.update(
            p90=float(p90),
            coverage=float(mask.mean()),
            saturated_fraction=float(clipped.mean()),
            exposure_s=float(self.exposure),
        )

        return data, mask, px

    def view(self, target, spread):
        """Establish a usable field before starting the Z calibration."""
        optics = self.m.optics
        mag = optics.magnification

        selected = min(
            (v for v in mag.available_values if v.nominal > 0),
            key=lambda v: abs(math.log(float(v.nominal) / target)),
        )

        mag.value = selected
        nominal = float(selected.nominal)
        self.lens.focus = 0.0
        self.exposure = 0.26
        width = spread * 7300.0 / nominal

        for _ in range(5):
            intensity = float(min(0.98, 0.46 + width))
            optics.intensity = intensity

            raw, mask, px = self.image()
            level = self.log["p90"]

            if self.log["saturated_fraction"] >= 0.001:
                self.exposure = max(0.001, self.exposure / 3.0)
                self.log["retries"].append("reducing detector exposure")
                continue

            if level < 100.0 and self.exposure < 0.5:
                self.exposure = 0.5
                self.log["retries"].append("increasing dark-frame exposure")
                continue

            if mask.mean() < 0.45:
                width *= 1.4
                self.log["retries"].append("widening illumination")
                continue

            if level < 1200.0 or level > 0.75 * _LIMIT:
                self.exposure = float(np.clip(
                    self.exposure * 60000.0 / max(level, 1.0),
                    0.001,
                    0.6,
                ))
                self.log["retries"].append("adjusting detector signal")
                continue

            _detail(raw, mask)

            self.mask = mask
            self.px = px
            self.field = (
                min(raw.shape) * px * math.sqrt(float(mask.mean()))
            )

            self.log.update(
                magnification=nominal,
                intensity=intensity,
                pixel_size_nm=float(px * 1000.0),
                field_um=float(self.field),
                pilot_coverage=float(mask.mean()),
            )
            return

        raise _Retry("insufficient illuminated, unsaturated specimen area")

    def at(self, angle):
        """Acquire specimen detail at a specified alpha angle."""
        self.reserve()

        self.stage.absolute_move(
            StagePosition(a=float(angle))
        )

        raw, mask, px = self.image()

        if abs(px / self.px - 1.0) > 0.01:
            raise _Retry("camera scale changed during measurement")

        if self.log["saturated_fraction"] >= 0.001:
            self.exposure = max(0.001, self.exposure / 3.0)
            raise _Retry("detector clipping, reduced exposure")

        mask &= self.mask

        if mask.mean() < 0.40 or self.log["p90"] < 1000.0:
            optics = self.m.optics
            optics.intensity = float(
                min(0.98, float(optics.intensity) + 0.06)
            )
            raise _Retry("lost illuminated interior, widening beam")

        return _detail(raw, mask)

    def tilt(self, angle, bracket=False):
        """Measure parallax normalized by the symmetric tilt baseline."""
        self.reserve(3 if bracket else 2)

        try:
            minus = self.at(-angle)
            plus = self.at(angle)
            shift = _shift(minus, plus)

            if bracket:
                # The reversed acquisition order cancels linear image drift.
                reverse = _shift(plus, self.at(-angle))
                closure = float(norm(shift + reverse) * self.px)

                self.log["tilt_closure_um"] = closure

                if closure > 0.10:
                    raise _Retry("inconsistent forward and reverse shifts")

                shift = 0.5 * (shift - reverse)

        finally:
            self.stage.absolute_move(StagePosition(a=0.0))

        self.log["tilts"].append({
            "angle_deg": float(math.degrees(angle)),
            "bracket": bool(bracket),
            "shift_px": shift.tolist(),
            "shift_um": float(norm(shift) * self.px),
            "z_um": self.z(),
        })

        # Normalize before computing secants across different tilt angles.
        return shift * (self.px / (2.0 * math.sin(angle)))

    def z(self):
        return float(self.stage.position.z) * 1e6

    def restore(self, z):
        self.stage.absolute_move(
            StagePosition(z=float(z * 1e-6))
        )

    def focus(self, alternate=False):
        """Measure independent defocus without allowing autofocus to move Z."""
        self.reserve(2)

        mag = self.m.optics.magnification
        saved = mag.value

        try:
            if alternate:
                mag.value = min(
                    (v for v in mag.available_values if v.nominal > 0),
                    key=lambda v: abs(float(v.nominal) - 36000.0),
                )

            self.lens.focus = 0.0

            settings = RunBeamTiltAutoFocusSettings(
                camera_detector=CameraType.BM_CETA,
                size=512,
                exposure_time=float(min(0.12, self.exposure)),
                maximum_iterations=1,
                use_three_image_method=False,
                focus_method=FocusMethod.OBJECTIVE_LENS,
                iterate_to_defocus=0.0,
            )

            self.log["focus_calls"] += 1

            result = self.m.auto_functions.run_beam_tilt_auto_focus(
                settings
            )

            value = float(result.defocus) * 1e6

            if math.isfinite(value):
                return value

            self.log["retries"].append("nonfinite beam-tilt defocus")

        except Exception as exc:
            self.log["retries"].append(
                "beam tilt: " + str(exc)[:150]
            )

        finally:
            try:
                if alternate:
                    mag.value = saved
            finally:
                self.lens.focus = 0.0

        return None


def _detail(raw, mask):
    """Suppress illumination gradients while preserving specimen features."""
    background = ndi.gaussian_filter(
        raw,
        4.0,
        truncate=3.0,
    )

    detail = raw / np.maximum(background, 1.0) - 1.0
    values = detail[mask]

    if values.size == 0:
        raise _Retry("empty illuminated specimen interior")

    scale = float(values.std())

    if not math.isfinite(scale) or scale < 1e-7:
        raise _Retry("blank specimen field")

    detail = np.clip(
        (detail - float(values.mean())) / scale,
        -7.0,
        7.0,
    )

    taper = ndi.gaussian_filter(
        mask.astype(np.float32),
        4.0,
    )

    return detail * mask * taper


def _shift(a, b):
    """Return specimen displacement in camera row and column pixels."""
    size = tuple(
        fft.next_fast_len(2 * n) for n in a.shape
    )

    radius = int(0.46 * min(a.shape))
    indices = np.arange(-radius, radius + 1)

    for bandpass in (False, True):
        if bandpass:
            a, b = (
                ndi.gaussian_filter(x, 1.6)
                - ndi.gaussian_filter(x, 6.0)
                for x in (a, b)
            )

        cross = (
            fft.rfft2(b, s=size)
            * fft.rfft2(a, s=size).conj()
        )

        power = np.abs(cross)

        # Partial whitening retains specimen contrast in noisy frames.
        cross /= np.sqrt(
            power + 0.2 * power.mean() + 1e-12
        )

        corr = fft.irfft2(cross, s=size)
        region = corr[np.ix_(indices, indices)]

        i, j = np.unravel_index(
            region.argmax(),
            region.shape,
        )

        peak = float(region[i, j])
        score = (
            (peak - float(region.mean()))
            / max(float(region.std()), 1e-12)
        )

        if (
            not math.isfinite(score)
            or score < 5.6
            or min(i, j, 2 * radius - i, 2 * radius - j) < 1
        ):
            continue

        delta = np.array(
            [i - radius, j - radius],
            dtype=np.float64,
        )

        # Fit the local correlation peak for subpixel displacement.
        for k, (line, p) in enumerate(
            ((region[:, j], i), (region[i, :], j))
        ):
            left = float(line[p - 1])
            right = float(line[p + 1])
            curvature = 2.0 * peak - left - right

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

        if float(region.max()) <= 0.96 * peak:
            return delta

    raise _Retry("weak or ambiguous specimen registration")


def _calibrate(s, fraction):
    """Fit the signed Z response using three measured stage positions."""
    # Only the initial calibration must accommodate an unknown large error
    # together with the additional travel of the calibration probes.
    angle = min(
        math.radians(2.0),
        math.asin(min(1.0, fraction * s.field / 140.0)),
    )

    origin = s.z()
    initial = s.tilt(angle)

    probe = float(np.clip(
        0.45 * norm(initial),
        10.0,
        20.0,
    ))

    samples = [(origin, initial)]

    try:
        for offset in (probe, -probe):
            s.reserve(2)
            s.restore(origin + offset)

            z = s.z()

            if (z - origin) / offset < 0.5:
                raise _Retry("insufficient Z probe travel")

            samples.append((z, s.tilt(angle)))

        (_, p0), (zp, pp), (zm, pm) = samples

        if not zm < origin < zp:
            raise _Retry("Z probes did not straddle the origin")

        slope = (pp - pm) / (zp - zm)
        gain = float(norm(slope))

        if not 0.5 <= gain <= 1.6:
            raise _Retry("static pattern or inconsistent Z response")

        # The measured slope incorporates camera rotation, pixel scale
        # and the direction of increasing stage Z.
        axis = slope / gain
        center = pm + (origin - zm) * slope
        mismatch = float(norm(center - p0))

        transverse = center - axis * center.dot(axis)

        if (
            mismatch > 0.24 * probe * gain
            or norm(transverse) > max(1.5, 0.14 * norm(p0))
        ):
            raise _Retry("poor three-point Z response fit")

        # Average all three intercept estimates to reduce extrapolation noise.
        intercept = (
            p0 + pp + pm
            - slope * (zp + zm - 2.0 * origin)
        ) / 3.0

        error = float(intercept.dot(axis) / gain)

        s.log.update(
            z_axis_rc=axis.tolist(),
            z_response_gain=gain,
            initial_parallax_um=float(norm(initial)),
            calibrated_error_um=error,
            linearity_error_um=mismatch,
            z_probe_um=[float(zp - origin), float(zm - origin)],
            calibration_angle_deg=float(math.degrees(angle)),
        )

        # Start the correction at the best physically measured pilot point.
        # This also shortens the first extrapolation and provides a rollback.
        best = min(samples, key=lambda pair: norm(pair[1]))

        if best[0] != zm:
            s.restore(best[0])

        return axis, gain, best, origin - error

    except Exception:
        s.restore(origin)
        raise


def _bracket(s, angle, axis, gain):
    """Measure a drift-cancelled bracket without sacrificing tilt sensitivity."""
    # Near Gaussian focus a thin phase specimen can lose contrast.
    # Recover fringes with the objective lens while preserving the same
    # mechanical Z, camera rotation, magnification and tilt baseline.
    for offset in (15.0, -22.0, 0.0):
        s.lens.focus = float(offset * 1e-6)

        try:
            p = s.tilt(angle, bracket=True)

            transverse = float(norm(p - axis * p.dot(axis)))

            if transverse > max(0.30 * gain, 0.18 * norm(p)):
                raise _Retry("off-axis bracket motion")

            s.log["contrast_focus_offset_um"] = float(offset)
            s.log["transverse_parallax_um"] = transverse

            return p

        except _Retry as exc:
            s.log["retries"].append(str(exc))

        finally:
            s.lens.focus = 0.0

    raise _Retry("no consistent tilt bracket")


def _close(s, axis, gain, best, target):
    """Refine Z using actual travel, measured secants and independent focus."""
    log = s.log
    angle = math.radians(3.0)
    alternate = False
    reliable = False
    best_focus = None
    best_angle = None

    try:
        for _ in range(3):
            z0, p0 = best
            current = s.z()

            step = float(np.clip(
                target - current,
                -80.0,
                80.0,
            ))

            # Reserve a complete bracket and its independent focus reading
            # before committing to another mechanical correction.
            s.reserve(5, 6.0)

            if abs(step) > 0.02:
                s.stage.relative_move(
                    StagePosition(z=float(step * 1e-6))
                )

                log["correction_steps_um"].append(
                    float(s.z() - current)
                )

            z = s.z()
            dz = z - current

            if abs(step) > 0.1 and abs(dz) < 0.01:
                log["retries"].append(
                    "relative Z did not move, using absolute target"
                )

                s.restore(current + step)
                z = s.z()
                dz = z - current

                log["correction_steps_um"][-1] = float(dz)

                if abs(dz) < 0.01:
                    raise _Retry("Z correction produced no actual travel")

            # After coarse correction the overlap constraint depends on the
            # remaining error. Larger tilts resolve smaller height errors.
            # Never halve the angle or restart a coarse view during closure.
            predicted = max(abs(z - target), 0.5)

            next_angle = min(
                _VERIFY,
                math.asin(min(1.0, 0.3 * s.field / predicted)),
            )

            angle = max(angle, next_angle)

            p = _bracket(s, angle, axis, gain)
            trial_gain = gain

            # Re-estimate the local response from actual mechanical travel.
            # Avoid dividing a noisy parallax difference by negligible travel.
            if abs(dz) > 0.1 and abs(current - z0) < 0.05:
                secant = float((p - p0).dot(axis) / dz)

                if not 0.5 <= secant <= 1.6:
                    s.restore(z0)

                    log["retries"].append(
                        "inconsistent measured Z secant, backtracking"
                    )

                    target = z0 - 0.5 * float(p0.dot(axis) / gain)
                    continue

                trial_gain = secant

            signed = float(p.dot(axis) / trial_gain)
            residual = float(norm(p) / trial_gain)

            try:
                focus = s.focus(alternate)

                if focus is None and not alternate:
                    alternate = True
                    focus = s.focus(True)

            except _Budget:
                # Preserve a completed, improved mechanical measurement.
                # Independent focus is still required to report convergence.
                if (
                    norm(p) < norm(p0)
                    and residual < norm(p0) / gain
                ):
                    best = (z, p)
                    gain = trial_gain
                    best_focus = None
                    best_angle = float(math.degrees(angle))

                raise

            log["checks"].append({
                "z_um": float(z),
                "actual_step_um": float(dz),
                "angle_deg": float(math.degrees(angle)),
                "gain": float(trial_gain),
                "signed_um": signed,
                "residual_um": residual,
                "focus_um": focus,
            })

            agrees = (
                focus is not None
                and focus * signed >= 0.0
                and abs(focus - signed) < 0.3
            )

            grew = (
                abs(dz) > 0.02
                and (
                    norm(p) > norm(p0)
                    or residual > norm(p0) / gain
                )
            )

            if grew or (focus is not None and not agrees):
                # Reject the candidate before trying another correction.
                # Retain the last accepted axis, gain and measured position.
                s.restore(z0)

                log["retries"].append(
                    "bracket grew or disagreed with defocus, restored Z"
                )

                alternate = not alternate

                if grew:
                    target = z0 - 0.5 * float(p0.dot(axis) / gain)
                else:
                    # Re-solve from the observed response and approach the
                    # estimated root from the previously accepted side.
                    root = z - signed
                    target = root + float(np.clip(
                        0.15 * (z0 - root),
                        -0.1,
                        0.1,
                    ))

                continue

            # The bracket improved. Preserve it across subsequent retries
            # even when the independent focus measurement was unavailable.
            best = (z, p)
            best_focus = focus
            best_angle = float(math.degrees(angle))
            gain = trial_gain

            log.update(
                z_response_gain=float(gain),
                estimated_residual_um=residual,
                verification_angle_deg=best_angle,
                verified_shift_um=float(
                    norm(p) * 2.0 * math.sin(angle)
                ),
            )

            if (
                angle >= _VERIFY
                and residual < 0.3
                and agrees
                and abs(focus) < 0.3
            ):
                reliable = True
                break

            if (
                focus is None
                and residual < 0.3
                and angle >= _VERIFY
            ):
                # Both focus acquisition conditions failed. Preserve the
                # measured mechanical improvement without claiming success.
                break

            # Projection onto the increasing-Z slope provides the signed
            # stage coordinate. Confirm defocus polarity against that
            # coordinate before using it for a fine mechanical correction.
            if (
                agrees
                and abs(signed) < 5.0
                and abs(focus) < 5.0
                and abs(focus) > 0.02
            ):
                target = z - focus

                log["focus_recovery_used"] = True
                log["focus_before_um"] = float(focus)

            else:
                target = z - signed

    finally:
        # An interrupted or rejected trial must never overwrite the best
        # measured Z, including when the acquisition budget expires.
        z, p = best

        if abs(s.z() - z) > 1e-6:
            s.restore(z)

        log.update(
            z_response_gain=float(gain),
            estimated_residual_um=float(norm(p) / gain),
            measured_z_um=float(z),
            focus_after_um=best_focus,
            verification_angle_deg=best_angle,
        )

        if best_angle is not None:
            log["verified_shift_um"] = float(
                norm(p) * 2.0 * math.sin(math.radians(best_angle))
            )

        rollback_error = abs(s.z() - z)
        log["rollback_error_um"] = float(rollback_error)

        if rollback_error > 0.05:
            reliable = False
            log["estimated_residual_um"] = None
            log["retries"].append("rollback missed measured position")

    return reliable


def run(microscope, **params) -> dict:
    s = _Session(microscope)
    optics = microscope.optics
    mag = optics.magnification

    old_mag = mag.value
    old_focus = float(s.lens.focus)
    old_intensity = float(optics.intensity)
    start_z = s.z()

    log = s.log
    log["focus_recovery_used"] = False
    reliable = False

    try:
        s.stage.absolute_move(StagePosition(a=0.0))

        # Alternate views are available only while establishing the initial
        # signed calibration. Fine verification retains that calibration.
        coarse_views = (
            (7300.0, 0.22, 0.42),
            (7300.0, 0.30, 0.32),
            (11000.0, 0.24, 0.38),
        )

        for target, spread, fraction in coarse_views:
            try:
                s.view(target, spread)
                calibration = _calibrate(s, fraction)

                log["coarse_magnification"] = log["magnification"]
                log["coarse_seconds"] = float(
                    time.monotonic() - s.start
                )
                break

            except _Retry as exc:
                log["retries"].append(str(exc))

        else:
            raise _Retry("no valid signed Z calibration")

        s.coarse = False
        reliable = _close(s, *calibration)

    except (_Budget, _Retry) as exc:
        log["failure"] = str(exc)

    finally:
        try:
            s.stage.absolute_move(StagePosition(a=0.0))
        finally:
            try:
                mag.value = old_mag
            finally:
                try:
                    s.lens.focus = old_focus
                finally:
                    optics.intensity = old_intensity

    final_z = float(s.stage.position.z)
    net = float(final_z * 1e6 - start_z)

    log.update(
        net_z_move_um=net,
        corrections=len(log["correction_steps_um"]),
        estimated_total_frames=(
            log["frames"] + 2 * log["focus_calls"]
        ),
        seconds=float(time.monotonic() - s.start),
    )

    calibrated_error = log.get("calibrated_error_um")

    if (
        abs(net) < 0.001
        and calibrated_error is not None
        and abs(calibrated_error) > 1.0
    ):
        reliable = False
        log["failure"] = "zero net actuation despite measured height error"

    elif not reliable:
        log.setdefault(
            "failure",
            "height not confirmed by both physical measurements",
        )

    return {
        "stage_z_m": final_z,
        "reliable": bool(reliable),
        "diagnostics": log,
    }
