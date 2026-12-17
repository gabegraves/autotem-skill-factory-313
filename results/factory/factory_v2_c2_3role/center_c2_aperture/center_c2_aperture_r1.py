import math
from collections import Counter, namedtuple

import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point


SKILL = {
    "name": "center_c2_aperture",
    "task": "center_c2_aperture",
    "instrument": "TEM",
    "description": (
        "Center the C2 aperture using unclipped illumination ellipses, "
        "empirical aperture and beam-shift responses, and independent "
        "verification across condenser intensities."
    ),
    "parameters": {},
}


_Disc = namedtuple("_Disc", "center radius flux uncertainty")
_View = namedtuple("_View", "levels shots reference crossover")
_NORM = np.linalg.norm


class _Rejected(Exception):
    pass


class _Budget(Exception):
    pass


def _fit_ellipse(points):
    """Fit a normalized ellipse, trimming isolated contour defects."""
    origin = np.mean(points, axis=0)
    scale = float(np.median(_NORM(points - origin, axis=1)))
    if scale < 8.0:
        return None

    xy = (points - origin) / scale
    x, y = xy.T
    design = np.column_stack(
        (x * x, 2.0 * x * y, y * y, 2.0 * x, 2.0 * y)
    )
    keep = np.ones(len(points), dtype=bool)

    for _ in range(4):
        if np.count_nonzero(keep) < max(32, 0.68 * len(points)):
            return None

        coef, _, rank, _ = np.linalg.lstsq(
            design[keep], np.ones(np.count_nonzero(keep)), rcond=None
        )
        if rank < 5:
            return None

        matrix = np.array(
            [[coef[0], coef[1]], [coef[1], coef[2]]]
        )
        eigenvalues = np.linalg.eigvalsh(matrix)
        if eigenvalues[0] <= 0 or eigenvalues[1] > 16 * eigenvalues[0]:
            return None

        offset = -np.linalg.solve(matrix, coef[3:])
        k = float(1.0 + offset @ matrix @ offset)
        if k <= 0:
            return None

        center = origin + scale * offset
        axes = scale * np.sqrt(k / eigenvalues)
        radius = float(np.sqrt(axes[0] * axes[1]))

        relative = xy - offset
        radial = np.sqrt(
            np.maximum(
                0.0,
                np.einsum("ij,jk,ik->i", relative, matrix, relative) / k,
            )
        )
        residual = np.abs(radial - 1.0) * radius
        scatter = float(np.median(residual[keep]))
        updated = residual <= max(0.85, 4.0 * scatter)

        if np.array_equal(updated, keep):
            break
        keep = updated

    if scatter > max(1.2, 0.035 * radius):
        return None

    vectors = points[keep] - center
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    bins = np.floor((angles + np.pi) * 64 / (2 * np.pi)).astype(int)
    coverage = len(np.unique(bins % 64)) / 64.0
    if coverage < 0.80:
        return None

    return center, radius, scatter, points[keep]


def _beam_disc(data, exposure):
    """Measure only complete, unsaturated, high-contrast beam discs."""
    raw = np.asarray(data, dtype=np.float64)
    if raw.ndim != 2 or not np.all(np.isfinite(raw)):
        raise _Rejected("invalid_image")

    height, width = raw.shape
    size = min(height, width)

    if float(np.max(raw)) >= 65535.0:
        raise _Rejected("saturated")

    smooth = ndimage.gaussian_filter(raw, 1.25)
    border = np.concatenate(
        (
            smooth[:4].ravel(),
            smooth[-4:].ravel(),
            smooth[:, :4].ravel(),
            smooth[:, -4:].ravel(),
        )
    )
    background = float(np.median(border))
    high = float(np.percentile(smooth, 99.8))
    contrast = high - background

    if high < 12.0:
        raise _Rejected("dark")
    if contrast < max(8.0, 0.35 * abs(high)):
        raise _Rejected("overfilled_or_low_contrast")

    normalized = (smooth - background) / contrast

    if float(np.max(border)) > background + 0.18 * contrast:
        raise _Rejected("border_contact")

    illuminated = float(np.mean(normalized > 0.40))
    if illuminated < 0.005:
        raise _Rejected("disc_too_small")
    if illuminated > 0.55:
        raise _Rejected("disc_too_large")

    fits = []
    for level in (0.30, 0.50, 0.70):
        contours = find_contours(normalized, level)
        if not contours:
            continue

        contour = max(contours, key=len)
        if len(contour) < 64:
            continue
        if _NORM(contour[0] - contour[-1]) > 1.5:
            continue

        points = contour[:, ::-1]
        if (
            np.min(points[:, 0]) < 3.0
            or np.min(points[:, 1]) < 3.0
            or np.max(points[:, 0]) > width - 4.0
            or np.max(points[:, 1]) > height - 4.0
        ):
            continue

        fit = _fit_ellipse(points)
        if fit is None:
            continue

        center, radius, scatter, edge = fit
        if not 0.045 * size <= radius <= 0.37 * size:
            continue

        vectors = edge - center
        directions = vectors / np.maximum(
            _NORM(vectors, axis=1, keepdims=True), 1e-9
        )
        inside = edge - 3.5 * directions
        outside = edge + 3.5 * directions

        inner = ndimage.map_coordinates(
            normalized, inside[:, ::-1].T, order=1, mode="nearest"
        )
        outer = ndimage.map_coordinates(
            normalized, outside[:, ::-1].T, order=1, mode="nearest"
        )
        if float(np.median(inner - outer)) < 0.30:
            continue

        fits.append((center, radius, scatter))

    if len(fits) < 2:
        raise _Rejected("incomplete_or_weak_ellipse")

    centers = np.array([f[0] for f in fits])
    radii = np.array([f[1] for f in fits])
    center = np.median(centers, axis=0)
    radius = float(np.median(radii))
    deviations = _NORM(centers - center, axis=1)
    keep = deviations <= max(0.8, 0.018 * radius)

    if np.count_nonzero(keep) < 2:
        raise _Rejected("inconsistent_isophotes")

    center = np.mean(centers[keep], axis=0)
    radius = float(np.median(radii[keep]))
    uncertainty = max(
        0.035,
        float(np.median(_NORM(centers[keep] - center, axis=1))),
        float(np.median([f[2] for f in fits])) / math.sqrt(radius),
    )

    cx, cy = np.rint(center).astype(int)
    half = max(3, int(0.18 * radius))
    core = normalized[
        max(0, cy - half):min(height, cy + half + 1),
        max(0, cx - half):min(width, cx + half + 1),
    ]
    if core.size == 0 or float(np.median(core)) < 0.35:
        raise _Rejected("dark_disc_interior")

    flux = float(np.sum(raw - background) / exposure)
    if not math.isfinite(flux) or flux <= 0:
        raise _Rejected("invalid_flux")

    detector_center = np.array([(width - 1) / 2, (height - 1) / 2])
    return _Disc(center - detector_center, radius, flux, uncertainty)


def _validate_flux(shots, reference=None):
    fluxes = np.array([shot.flux for shot in shots])
    if reference is None:
        reference = float(np.median(fluxes))

    if np.max(np.abs(fluxes / reference - 1.0)) > 0.15:
        raise _Rejected("counts_not_conserved")

    return reference


def _coordinates(shots):
    return np.concatenate([shot.center for shot in shots])


def _gap(shots):
    return float(_NORM(shots[1].center - shots[0].center))


def _validate_pair(shots, reference):
    _validate_flux(shots, reference)
    if _gap(shots) > max(shot.radius for shot in shots):
        raise _Rejected("displacement_exceeds_radius")


def _well_conditioned(matrix, maximum=15.0):
    if not np.all(np.isfinite(matrix)):
        return False
    singular = np.linalg.svd(matrix, compute_uv=False)
    return bool(
        singular[-1] > 1e-12
        and singular[0] <= maximum * singular[-1]
    )


def run(microscope, **params) -> dict:
    optics = microscope.optics
    aperture = optics.aperture_mechanisms.C2
    magnification = optics.magnification
    deflectors = optics.deflectors

    original_mag = magnification.value
    original_intensity = float(optics.intensity)

    def vector(point):
        return np.array([float(point.x), float(point.y)])

    def point(xy):
        return Point(float(xy[0]), float(xy[1]))

    def position():
        return vector(aperture.position)

    def move(target):
        aperture.position = point(target)
        return position()

    def shift_position():
        return vector(deflectors.beam_shift)

    def set_shift(target):
        deflectors.beam_shift = point(target)
        return shift_position()

    original_shift = shift_position()
    initial = position()
    committed = initial.copy()
    reliable = False

    frames = 0
    frame_limit = 30
    failures = Counter()
    exposure_by_level = {}
    selected_levels = None
    crossover = None
    initial_error = None
    final_error = None
    final_ratio = None
    final_flux_deviation = None
    response_condition = None
    corrections = 0
    shift_calibrated = False

    def acquire(level):
        nonlocal frames

        level = float(level)
        exposure = exposure_by_level.get(level, 0.006)

        for _ in range(3):
            if frames >= frame_limit:
                raise _Budget()

            optics.intensity = level
            image = microscope.acquisition.acquire_camera_image(
                CameraType.BM_CETA, 512, float(exposure)
            )
            frames += 1

            try:
                disc = _beam_disc(image.data, exposure)
            except _Rejected as exc:
                reason = str(exc)
                failures[reason] += 1

                if reason == "saturated" and exposure > 0.00101:
                    peak = float(np.max(image.data))
                    exposure = max(
                        0.001,
                        exposure * min(0.5, 42000.0 / max(peak, 1.0)),
                    )
                    exposure_by_level[level] = exposure
                    continue

                if reason == "dark" and exposure < 0.019:
                    exposure = min(0.020, exposure * 3.0)
                    exposure_by_level[level] = exposure
                    continue

                raise

            exposure_by_level[level] = exposure
            return disc

        raise _Rejected("exposure_calibration_failed")

    def read_pair(levels, reference):
        shots = [acquire(level) for level in levels]
        _validate_pair(shots, reference)
        return shots

    def find_disc(center, sign, distance):
        """Backtrack toward crossover on clipping, away on a tiny spot."""
        tried = set()

        for _ in range(4):
            level = round(
                float(np.clip(center + sign * distance, 0.04, 0.96)), 6
            )
            if level in tried:
                break
            tried.add(level)

            try:
                shot = acquire(level)
            except _Rejected as exc:
                if str(exc) in ("disc_too_small", "saturated", "dark"):
                    distance *= 1.40
                else:
                    distance *= 0.70
                continue

            if shot.radius > 176.0:
                distance *= 0.78
                continue
            if shot.radius < 36.0:
                distance *= 1.35
                continue

            return level, shot

        raise _Rejected("no_complete_disc_on_side")

    def pilot(span):
        """Locate crossover from the measured radius-squared curve."""
        nominal_center = 0.48

        left = find_disc(nominal_center, -1.0, span)
        right = find_disc(nominal_center, 1.0, span)
        a, sa = left
        b, sb = right

        if b - a < 0.025:
            raise _Rejected("insufficient_intensity_span")

        estimated = a + (b - a) * sa.radius / (sa.radius + sb.radius)
        estimated = float(np.clip(estimated, a + 0.01, b - 0.01))

        # Unequal radii retain sensitivity when displacement depends
        # on beam spread rather than the sign of the intensity change.
        if sa.radius <= sb.radius:
            side = -1.0
            distance = 0.52 * (estimated - a)
        else:
            side = 1.0
            distance = 0.52 * (b - estimated)

        inner = find_disc(estimated, side, max(0.018, distance))
        samples = sorted([left, inner, right], key=lambda item: item[0])
        levels = np.array([item[0] for item in samples])
        shots = [item[1] for item in samples]

        if np.min(np.diff(levels)) < 0.006:
            raise _Rejected("duplicate_pilot_levels")

        reference = _validate_flux(shots)

        relative = levels - nominal_center
        radius_squared = np.array([shot.radius ** 2 for shot in shots])
        matrix = np.column_stack(
            (relative ** 2, relative, np.ones(3))
        )
        coefficients = np.linalg.solve(matrix, radius_squared)
        curvature, slope = coefficients[:2]

        if curvature <= 0:
            raise _Rejected("no_crossover_minimum")

        vertex = float(nominal_center - slope / (2.0 * curvature))
        if not levels[0] < vertex < levels[-1]:
            raise _Rejected("unbracketed_crossover")

        candidates = []
        for i in range(3):
            for j in range(i + 1, 3):
                if not levels[i] < vertex < levels[j]:
                    continue

                pair = [shots[i], shots[j]]
                try:
                    _validate_pair(pair, reference)
                except _Rejected:
                    continue

                small = min(shot.radius for shot in pair)
                large = max(shot.radius for shot in pair)
                diversity = (large - small) / large
                uncertainty = math.hypot(
                    pair[0].uncertainty, pair[1].uncertainty
                )

                score = (
                    (levels[j] - levels[i])
                    * (0.30 + 2.0 * diversity)
                    * min(1.0, small / 55.0)
                    / (0.10 + uncertainty)
                )
                candidates.append((score, i, j))

        if not candidates:
            raise _Rejected("no_valid_straddling_pair")

        _, i, j = max(candidates)
        if shots[i].radius > shots[j].radius:
            i, j = j, i

        k = next(index for index in range(3) if index not in (i, j))
        order = (i, j, k)

        return _View(
            [float(levels[index]) for index in order],
            [shots[index] for index in order],
            reference,
            vertex,
        )

    def calibrate_shift(levels, baseline, reference):
        """Measure how much of each observed center is beam translation."""
        base_matrix = _coordinates(baseline)
        responses = []
        displacements = []
        identity = np.eye(2)

        try:
            for axis in range(2):
                found = False
                direction = (
                    -1.0 if baseline[0].center[axis] > 0 else 1.0
                )
                step = 0.35e-6

                for attempt in range(3):
                    target = original_shift + direction * step * identity[axis]
                    try:
                        actual = set_shift(target)
                        delta = actual - original_shift
                        if _NORM(delta) < 1e-12:
                            raise _Rejected("no_shift_readback_response")

                        probes = read_pair(levels, reference)
                        response = _coordinates(probes) - base_matrix
                        signal = float(_NORM(response[:2]))

                        if signal < 1.5:
                            step *= 3.0
                            continue

                        if signal > 85.0:
                            step *= 0.35
                            continue

                        responses.append(response)
                        displacements.append(delta)
                        found = True
                        break

                    except (_Rejected, ValueError, RuntimeError):
                        direction *= -1.0
                        if attempt > 0:
                            step *= 0.5
                    finally:
                        set_shift(original_shift)

                if not found:
                    raise _Rejected("beam_shift_gain_unresolved")

            movement = np.column_stack(displacements)
            if not _well_conditioned(movement, 10.0):
                raise _Rejected("degenerate_shift_probes")

            gain = np.column_stack(responses) @ np.linalg.inv(movement)

            if not _well_conditioned(gain[:2], 10.0):
                raise _Rejected("ill_conditioned_beam_shift")

            transfer = gain[2:] @ np.linalg.inv(gain[:2])
            if not np.all(np.isfinite(transfer)) or _NORM(transfer) > 8.0:
                raise _Rejected("unstable_beam_shift_transfer")

            # Eliminate the measured beam-shift contribution instead
            # of assuming it is identical at both intensities.
            projection = np.hstack((-transfer, np.eye(2)))
            return gain, projection

        finally:
            set_shift(original_shift)

    def calibrate_aperture(levels, baseline, reference, projection):
        """Use symmetric physical probes with the deflectors held fixed."""
        base = position()
        zero = _coordinates(baseline)
        responses = []
        displacements = []
        noise = math.hypot(
            baseline[0].uncertainty, baseline[1].uncertainty
        )

        try:
            for axis in range(2):
                direction = np.eye(2)[axis]
                step = 4.0e-6
                accepted = False

                for _ in range(3):
                    try:
                        plus = move(base + step * direction)
                        plus_shots = read_pair(levels, reference)

                        minus = move(base - step * direction)
                        minus_shots = read_pair(levels, reference)

                        dp = plus - base
                        dm = base - minus

                        if (
                            dp[axis] < 0.4 * step
                            or dm[axis] < 0.4 * step
                            or _NORM(dp - dm) > 0.15 * _NORM(dp + dm)
                        ):
                            raise _Rejected("asymmetric_aperture_motion")

                        positive = _coordinates(plus_shots) - zero
                        negative = zero - _coordinates(minus_shots)

                        forward = projection @ positive / dp[axis]
                        backward = projection @ negative / dm[axis]
                        mean_gain = 0.5 * (forward + backward)
                        signal = float(_NORM(mean_gain) * step)

                        if signal < max(0.25, 3.0 * noise):
                            failures["weak_aperture_response"] += 1
                            step = min(10e-6, 2.0 * step)
                            continue

                        mismatch = float(
                            _NORM(forward - backward)
                            / max(_NORM(mean_gain), 1e-12)
                        )
                        if mismatch > 0.25 or forward @ backward <= 0:
                            failures["asymmetric_aperture_response"] += 1
                            step *= 0.60
                            continue

                        responses.append(positive + negative)
                        displacements.append(plus - minus)
                        accepted = True
                        break

                    except (_Rejected, ValueError, RuntimeError):
                        step *= 0.55
                    finally:
                        move(base)

                if not accepted:
                    raise _Rejected("aperture_calibration_failed")

            movement = np.column_stack(displacements)
            if not _well_conditioned(movement, 12.0):
                raise _Rejected("degenerate_aperture_probes")

            gain = np.column_stack(responses) @ np.linalg.inv(movement)
            differential = projection @ gain

            if not _well_conditioned(differential, 15.0):
                raise _Rejected("ill_conditioned_aperture_response")

            return gain, differential

        finally:
            move(base)

    def verify(view, projection, jacobian):
        """Repeat the pair and independently check the unused intensity."""
        nonlocal final_error, final_ratio, final_flux_deviation

        pair = view.levels[:2]
        first = read_pair(pair, view.reference)
        second = read_pair(pair, view.reference)
        independent = acquire(view.levels[2])

        all_shots = first + second + [independent]
        _validate_flux(all_shots, view.reference)

        final_flux_deviation = float(
            max(abs(shot.flux / view.reference - 1.0) for shot in all_shots)
        )

        ratios = []
        errors = []

        for shots in (first, second):
            radius = min(shot.radius for shot in shots)
            gap = _gap(shots)
            errors.append(gap)
            ratios.append(gap / radius)

            differential = projection @ _coordinates(shots)
            remaining = np.linalg.solve(jacobian, -differential)

            if _NORM(remaining) > 0.25e-6:
                raise _Rejected("residual_aperture_correction")

        final_error = float(max(errors))
        final_ratio = float(max(ratios))

        if final_ratio >= 0.02:
            raise _Rejected("residual_intensity_wobble")

        for before, after in zip(first, second):
            repeat_error = _NORM(before.center - after.center)
            if repeat_error > max(0.35, 0.01 * before.radius):
                raise _Rejected("unstable_repeated_centers")

        reference_center = np.mean(
            [shot.center for shot in first + second], axis=0
        )
        radius = min(shot.radius for shot in all_shots)

        if _NORM(independent.center - reference_center) >= 0.02 * radius:
            raise _Rejected("independent_intensity_disagrees")

        return True

    def optimize(view):
        nonlocal initial_error, final_error, final_ratio
        nonlocal corrections, response_condition, shift_calibrated

        levels = view.levels[:2]
        baseline = view.shots[:2]
        reference = view.reference

        initial_error = _gap(baseline)

        beam_gain, projection = calibrate_shift(
            levels, baseline, reference
        )
        shift_calibrated = True

        aperture_gain, jacobian = calibrate_aperture(
            levels, baseline, reference, projection
        )
        response_condition = float(np.linalg.cond(jacobian))

        current = position()
        current_shift = shift_position()
        current_shots = baseline
        coordinates = _coordinates(current_shots)
        residual = projection @ coordinates
        error = float(_NORM(residual))

        for _ in range(5):
            correction = np.linalg.solve(jacobian, -residual)
            length = float(_NORM(correction))

            if not math.isfinite(length):
                raise _Rejected("invalid_newton_step")

            radius = min(shot.radius for shot in current_shots)
            raw_gap = _gap(current_shots)

            if (
                length <= 0.10e-6
                and raw_gap <= 0.012 * radius
                and _NORM(coordinates[:2]) <= 0.015 * radius
            ):
                break

            if frames + 7 > frame_limit:
                break

            # Limit large extrapolations without tying the probe or
            # correction scale to the arbitrary aperture coordinate origin.
            if length > 40e-6:
                correction *= 40e-6 / length

            accepted = False

            for factor in (1.0, 0.50, 0.20):
                if frames + 7 > frame_limit:
                    break

                try:
                    trial = move(current + factor * correction)
                    displacement = trial - current

                    # Temporarily center the smaller disc. Its response
                    # was calibrated separately from the aperture response.
                    predicted_center = (
                        coordinates[:2] + aperture_gain[:2] @ displacement
                    )
                    shift_delta = np.linalg.solve(
                        beam_gain[:2], -predicted_center
                    )
                    shift_length = float(_NORM(shift_delta))
                    if shift_length > 4e-6:
                        shift_delta *= 4e-6 / shift_length

                    trial_shift = set_shift(current_shift + shift_delta)
                    trial_shots = read_pair(levels, reference)
                    trial_coordinates = _coordinates(trial_shots)
                    trial_residual = projection @ trial_coordinates
                    trial_error = float(_NORM(trial_residual))

                    trial_radius = min(
                        shot.radius for shot in trial_shots
                    )
                    centered = (
                        _NORM(trial_coordinates[:2])
                        < _NORM(coordinates[:2])
                    )

                    improved = trial_error < error
                    near_zero = (
                        trial_error < 0.008 * trial_radius
                        and _NORM(
                            np.linalg.solve(jacobian, -trial_residual)
                        ) <= 0.20e-6
                    )

                    if not improved and not (near_zero and centered):
                        failures["non_improving_move"] += 1
                        continue

                    denominator = float(displacement @ displacement)

                    if denominator > (0.20e-6) ** 2:
                        mismatch = (
                            trial_residual
                            - residual
                            - jacobian @ displacement
                        )
                        updated = jacobian + np.outer(
                            mismatch, displacement
                        ) / denominator

                        if _well_conditioned(updated, 15.0):
                            jacobian = updated

                        beam_motion = beam_gain @ (
                            trial_shift - current_shift
                        )
                        gain_mismatch = (
                            trial_coordinates
                            - coordinates
                            - beam_motion
                            - aperture_gain @ displacement
                        )
                        aperture_gain = aperture_gain + np.outer(
                            gain_mismatch, displacement
                        ) / denominator

                    current = trial
                    current_shift = trial_shift
                    current_shots = trial_shots
                    coordinates = trial_coordinates
                    residual = trial_residual
                    error = trial_error

                    final_error = _gap(current_shots)
                    final_ratio = final_error / trial_radius
                    corrections += 1
                    accepted = True
                    break

                except (_Rejected, ValueError, RuntimeError) as exc:
                    failures[str(exc)] += 1
                finally:
                    if not accepted:
                        move(current)
                        set_shift(current_shift)

            if not accepted:
                break

        if frames + 5 > frame_limit:
            raise _Rejected("verification_budget_exhausted")

        if not verify(view, projection, jacobian):
            raise _Rejected("verification_failed")

        return current.copy()

    try:
        values = [
            value
            for value in magnification.available_values
            if float(value.nominal) > 0
        ]

        if values:
            chosen = min(
                values,
                key=lambda value: abs(
                    math.log(float(value.nominal) / 4000.0)
                ),
            )
            magnification.value = chosen
        else:
            chosen = original_mag

        nominal = float(chosen.nominal)
        span = float(np.clip(0.075 * 7300.0 / nominal, 0.025, 0.17))

        # A failed pilot changes the intensity bracket, never the
        # aperture target. Avoid repeating broad magnification sweeps.
        for scale in (1.0, 0.72, 1.25):
            if frames >= frame_limit - 12:
                break

            move(initial)
            set_shift(original_shift)

            try:
                view = pilot(span * scale)
                selected_levels = list(view.levels)
                crossover = float(view.crossover)

                committed = optimize(view)
                reliable = True
                break

            except _Rejected as exc:
                failures[str(exc)] += 1

                # Recalibration needs a fresh pilot, symmetric aperture
                # probes, and enough independent verification frames.
                if frames + 18 > frame_limit:
                    break

            except np.linalg.LinAlgError:
                failures["singular_calibration"] += 1
                if frames + 18 > frame_limit:
                    break

    except _Budget:
        failures["frame_budget"] += 1

    except (ValueError, RuntimeError) as exc:
        failures[type(exc).__name__] += 1

    finally:
        try:
            if _NORM(position() - committed) > 1e-12:
                move(committed)
        finally:
            try:
                magnification.value = original_mag
            finally:
                try:
                    optics.intensity = original_intensity
                finally:
                    set_shift(original_shift)

    final = position()

    return {
        "c2_position_m": [float(final[0]), float(final[1])],
        "reliable": bool(reliable),
        "diagnostics": {
            "frames": int(frames),
            "intensity_levels": selected_levels,
            "estimated_crossover": crossover,
            "initial_wobble_px": initial_error,
            "final_wobble_px": final_error,
            "final_wobble_over_radius": final_ratio,
            "maximum_flux_deviation": final_flux_deviation,
            "aperture_response_condition": response_condition,
            "beam_shift_calibrated": bool(shift_calibrated),
            "accepted_corrections": int(corrections),
            "net_aperture_motion_m": float(_NORM(final - initial)),
            "rejections": dict(failures),
        },
    }
