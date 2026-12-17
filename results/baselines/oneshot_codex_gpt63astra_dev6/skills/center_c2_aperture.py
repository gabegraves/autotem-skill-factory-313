import math

import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition


SKILL = {
    "name": "center_c2_aperture",
    "task": "center_c2_aperture",
    "instrument": "TEM",
    "description": "Center the C2 aperture by measuring and minimizing beam displacement during condenser intensity changes.",
    "parameters": {},
}


def _beam_center(image):
    """Estimate the illumination center from multiple circular isophotes."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or not np.all(np.isfinite(image)):
        return None

    # Suppress shot noise and dark specimen features.
    image = ndimage.gaussian_filter(image, 1.2)
    image = ndimage.maximum_filter(image, size=5)[1::2, 1::2]
    image = ndimage.gaussian_filter(image, 1.3)

    height, width = image.shape
    size = min(height, width)
    low, high = np.percentile(image, [2.0, 99.95])
    contrast = high - low

    if contrast <= max(1e-12, 0.025 * abs(high)):
        return None

    image = (image - low) / contrast
    fits = []

    for level in (0.25, 0.45, 0.65, 0.80):
        contours = find_contours(image, level)
        if not contours:
            continue

        contour = max(contours, key=len)
        if len(contour) < 24:
            continue

        points = contour[:, ::-1].copy()
        keep = np.ones(len(points), dtype=bool)

        for _ in range(4):
            xy = points[keep]
            if len(xy) < 20:
                break

            origin = np.mean(xy, axis=0)
            u = xy - origin
            matrix = np.column_stack(
                (2.0 * u, np.ones(len(u), dtype=np.float64))
            )
            rhs = np.sum(u * u, axis=1)
            solution, _, rank, _ = np.linalg.lstsq(
                matrix, rhs, rcond=None
            )
            if rank < 3:
                break

            center = origin + solution[:2]
            distances = np.linalg.norm(points - center, axis=1)
            radius = float(np.median(distances[keep]))
            residuals = np.abs(distances - radius)
            scatter = float(np.median(residuals[keep]))
            new_keep = residuals < max(1.0, 3.5 * scatter)

            if np.array_equal(new_keep, keep):
                break
            keep = new_keep

        if np.count_nonzero(keep) < 20 or rank < 3:
            continue
        if not 4.0 <= radius <= 0.68 * size:
            continue
        if scatter > max(1.5, 0.085 * radius):
            continue
        if not (0 <= center[0] < width and 0 <= center[1] < height):
            continue

        vectors = points[keep] - center
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        bins = np.floor((angles + math.pi) * 32 / (2 * math.pi))
        coverage = len(np.unique(bins.astype(int))) / 32.0
        if coverage < 0.53:
            continue

        # Reject contours belonging to dark particles.
        cx, cy = np.rint(center).astype(int)
        cx = min(width - 1, max(0, cx))
        cy = min(height - 1, max(0, cy))
        half = max(2, int(0.22 * radius))
        core = image[
            max(0, cy - half):min(height, cy + half + 1),
            max(0, cx - half):min(width, cx + half + 1),
        ]
        if np.percentile(core, 75) < level:
            continue

        weight = coverage ** 2 / (0.25 + scatter ** 2)
        fits.append((center, radius, weight, scatter))

    if not fits:
        return None

    centers = np.array([f[0] for f in fits])
    radii = np.array([f[1] for f in fits])
    weights = np.array([f[2] for f in fits])

    middle = np.median(centers, axis=0)
    deviations = np.linalg.norm(centers - middle, axis=1)
    valid = deviations <= max(1.5, 0.045 * np.median(radii))

    if not np.any(valid):
        return None

    center = np.average(centers[valid], axis=0, weights=weights[valid])
    radius = float(np.median(radii[valid]))
    uncertainty = float(
        np.median(np.linalg.norm(centers[valid] - center, axis=1))
        + np.median([f[3] for f in fits]) / math.sqrt(max(radius, 1.0))
    )
    if np.count_nonzero(valid) == 1:
        uncertainty += 0.5

    # Convert back to original camera pixels.
    center = 2.0 * center + 1.0
    return center, 2.0 * radius, max(0.08, 2.0 * uncertainty)


def run(microscope, **params) -> dict:
    optics = microscope.optics
    aperture = optics.aperture_mechanisms.C2
    stage = microscope.specimen.stage
    magnification = optics.magnification

    original_mag = magnification.value
    original_intensity = float(optics.intensity)
    original_shift = optics.deflectors.beam_shift
    original_shift = Point(float(original_shift.x), float(original_shift.y))

    def position():
        p = aperture.position
        return np.array([float(p.x), float(p.y)], dtype=np.float64)

    def move(target):
        aperture.position = Point(float(target[0]), float(target[1]))
        return position()

    initial = position()
    best_position = initial.copy()
    best_error = float("inf")
    initial_error = float("inf")
    frames = 0
    reliable = False
    selected_levels = None

    def acquire(level):
        nonlocal frames
        optics.intensity = float(level)
        img = microscope.acquisition.acquire_camera_image(
            CameraType.BM_CETA, 512, 0.04
        )
        frames += 1
        return _beam_center(img.data.astype(np.float64))

    def measure(levels):
        # Repeat the same intensity trajectory to limit hysteresis.
        optics.intensity = float(levels[-1])
        return [acquire(level) for level in levels]

    def difference(shots, pair):
        i, j = pair
        if shots[i] is None or shots[j] is None:
            return None
        return shots[j][0] - shots[i][0]

    def choose_view():
        mags = [
            value for value in magnification.available_values
            if float(value.nominal) > 0
        ]
        if not mags:
            return None

        targets = [3000.0, 1000.0, 350.0, 120.0, 10000.0, 30000.0]
        visited = set()
        candidate = None
        candidate_score = -1.0

        for target in targets:
            mag = min(
                mags,
                key=lambda v: abs(math.log(float(v.nominal) / target)),
            )
            nominal = float(mag.nominal)
            if nominal in visited:
                continue
            visited.add(nominal)
            magnification.value = mag

            samples = {}
            for level in (0.22, 0.48, 0.78):
                shot = acquire(level)
                if shot is not None:
                    samples[level] = shot

            if len(samples) < 2:
                for level in (0.35, 0.63, 0.90):
                    shot = acquire(level)
                    if shot is not None:
                        samples[level] = shot
                    if len(samples) >= 3:
                        break

            if len(samples) < 2:
                continue

            levels = sorted(samples)
            best_pair = None
            score = -1.0

            for i, a in enumerate(levels):
                for b in levels[i + 1:]:
                    ca, ra, ua = samples[a]
                    cb, rb, ub = samples[b]
                    separation = float(np.linalg.norm(cb - ca))
                    radius_change = abs(ra - rb) / max(ra, rb)
                    size_quality = min(1.0, max(ra, rb) / 80.0)
                    visibility = min(1.0, 225.0 / max(ra, rb))
                    value = (
                        (b - a)
                        * (0.35 + radius_change + min(separation / 20.0, 2.0))
                        * size_quality
                        * visibility
                        / (0.3 + ua + ub)
                    )
                    if value > score:
                        score = value
                        best_pair = (a, b)

            if score > candidate_score:
                candidate_score = score
                chosen = list(best_pair)
                remaining = [v for v in levels if v not in chosen]
                if remaining:
                    extra = max(
                        remaining,
                        key=lambda v: (
                            abs(samples[v][1] - samples[chosen[0]][1])
                            + abs(samples[v][1] - samples[chosen[1]][1])
                        ) / (0.3 + samples[v][2]),
                    )
                    chosen.append(extra)
                candidate = (mag, sorted(chosen))

            radii = [samples[v][1] for v in best_pair]
            errors = [samples[v][2] for v in best_pair]
            if 45.0 <= max(radii) <= 225.0 and max(errors) < 2.0:
                break

        return candidate

    try:
        if abs(float(stage.position.a)) > 1e-9:
            stage.absolute_move(StagePosition(a=0.0))

        # Remove deliberate beam translation while measuring illumination.
        optics.deflectors.beam_shift = Point(0.0, 0.0)

        view = choose_view()
        if view is None and np.linalg.norm(initial) > 0:
            try:
                move(np.zeros(2))
                view = choose_view()
                if view is not None:
                    best_position = position()
            except (ValueError, RuntimeError):
                pass

        if view is not None:
            mag, levels = view
            magnification.value = mag
            base = position()
            baseline = measure(levels)

            # Identify the local two-dimensional aperture response directly
            # in camera coordinates, including image rotation and axis signs.
            probe = max(2e-6, 0.35 * float(np.linalg.norm(base)))
            calibration = None

            for attempt in range(5):
                probes = []
                displacements = []
                failed = False

                for axis in range(2):
                    direction = -1.0 if base[axis] > 0.0 else 1.0
                    target = base.copy()
                    target[axis] += direction * probe

                    try:
                        actual = move(target)
                    except (ValueError, RuntimeError):
                        target[axis] = base[axis] - direction * probe
                        try:
                            actual = move(target)
                        except (ValueError, RuntimeError):
                            failed = True
                            break

                    displacements.append(actual - base)
                    probes.append(measure(levels))

                move(base)

                if failed:
                    probe *= 0.3
                    continue

                movement = np.column_stack(displacements)
                if (
                    abs(np.linalg.det(movement)) < 1e-24
                    or np.linalg.cond(movement) > 20.0
                ):
                    probe *= 2.5
                    continue

                best_score = -1.0
                maximum_response = 0.0
                usable_pairs = 0

                for i in range(len(levels)):
                    for j in range(i + 1, len(levels)):
                        pair = (i, j)
                        w0 = difference(baseline, pair)
                        wx = difference(probes[0], pair)
                        wy = difference(probes[1], pair)

                        if w0 is None or wx is None or wy is None:
                            continue

                        usable_pairs += 1
                        response = np.column_stack((wx - w0, wy - w0))
                        jacobian = response @ np.linalg.inv(movement)
                        singular = np.linalg.svd(
                            jacobian, compute_uv=False
                        )
                        signal = float(singular[-1] * probe)
                        maximum_response = max(maximum_response, signal)

                        if singular[-1] <= 0 or singular[0] > 12 * singular[-1]:
                            continue

                        noise = math.hypot(
                            baseline[i][2], baseline[j][2]
                        )
                        score = signal / max(0.15, noise)
                        score *= math.sqrt(levels[j] - levels[i])

                        if score > best_score:
                            best_score = score
                            calibration = (
                                pair, jacobian, w0, noise, probe
                            )

                if calibration is not None and best_score >= 3.0:
                    break

                if usable_pairs == 0:
                    probe *= 0.35
                elif maximum_response < 2.0:
                    probe *= 3.0
                else:
                    probe *= 0.5

            if calibration is not None:
                pair, jacobian, wobble, noise, probe = calibration
                selected_levels = [float(levels[k]) for k in pair]
                initial_error = float(np.linalg.norm(wobble))
                best_error = initial_error
                best_position = base.copy()
                current = base.copy()
                current_error = initial_error
                damping = 1.0

                def read_wobble():
                    shots = measure(selected_levels)
                    return difference(shots, (0, 1))

                # Refine with measured residuals and secant updates.
                for _ in range(6):
                    if current_error <= max(0.12, 0.45 * noise):
                        break

                    correction = np.linalg.lstsq(
                        jacobian, -wobble, rcond=1e-5
                    )[0]
                    length = float(np.linalg.norm(correction))
                    if not np.isfinite(length) or length < 1e-12:
                        break

                    limit = max(5.0 * probe, 1.5 * np.linalg.norm(current))
                    if length > limit:
                        correction *= limit / length

                    accepted = False
                    for factor in (damping, damping * 0.4, damping * 0.15):
                        try:
                            trial = move(current + factor * correction)
                        except (ValueError, RuntimeError):
                            continue

                        measured = read_wobble()
                        if measured is None:
                            move(current)
                            continue

                        error = float(np.linalg.norm(measured))
                        delta = trial - current
                        denom = float(delta @ delta)

                        if error < best_error:
                            best_error = error
                            best_position = trial.copy()

                        if error < current_error:
                            if denom > 1e-24:
                                mismatch = measured - wobble - jacobian @ delta
                                updated = jacobian + np.outer(
                                    mismatch, delta
                                ) / denom
                                if np.linalg.cond(updated) < 15.0:
                                    jacobian = updated

                            current = trial
                            wobble = measured
                            current_error = error
                            damping = min(1.0, factor * 1.5)
                            accepted = True
                            break

                        move(current)

                    if not accepted:
                        break

                if np.linalg.norm(position() - best_position) > 1e-12:
                    move(best_position)

                # Independently verify the final physical aperture setting.
                verification = read_wobble()
                if verification is not None:
                    best_error = float(np.linalg.norm(verification))
                    reliable = bool(
                        best_error <= max(0.35, 1.5 * noise)
                        or (
                            initial_error > 2.0
                            and best_error < 0.035 * initial_error
                        )
                    )

    finally:
        try:
            if np.linalg.norm(position() - best_position) > 1e-12:
                move(best_position)
        finally:
            try:
                optics.intensity = original_intensity
                optics.deflectors.beam_shift = original_shift
                magnification.value = original_mag
            finally:
                if abs(float(stage.position.a)) > 1e-9:
                    stage.absolute_move(StagePosition(a=0.0))

    final = position()
    result = {
        "c2_position_m": [float(final[0]), float(final[1])],
        "reliable": bool(reliable),
    }

    if not reliable:
        result["diagnostics"] = {
            "frames": int(frames),
            "intensity_levels": selected_levels,
            "initial_wobble_px": (
                float(initial_error) if math.isfinite(initial_error) else None
            ),
            "final_wobble_px": (
                float(best_error) if math.isfinite(best_error) else None
            ),
        }

    return result
