import math
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy import fft, ndimage
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": (
        "Count nanoparticles in a rectangular specimen region using "
        "dose-controlled bright-field TEM, repeat-frame focus calibration, "
        "independent image registration and exclusive spatial ownership."
    ),
    "parameters": {},
}


class _Frame(NamedTuple):
    center: np.ndarray
    pixel_nm: float
    image: np.ndarray
    mask: np.ndarray
    clearance: np.ndarray
    level: float
    exposure: float


class _Tile(NamedTuple):
    center: np.ndarray
    pixel_nm: float
    mask: np.ndarray
    peaks: np.ndarray

    @property
    def xy(self):
        return self.peaks[:, :2]

    @property
    def area(self):
        return float(self.mask.sum()) * self.pixel_nm ** 2

    @property
    def diameter(self):
        return min(
            2.0 * math.sqrt(self.area / math.pi),
            0.96 * min(self.mask.shape) * self.pixel_nm,
        )


def _mad(values):
    if not values.size:
        return 0.0
    median = np.median(values)
    return float(np.median(np.abs(values - median)) / 0.67448975)


def _prepare(raw, pixel_nm, center, exposure, level):
    # Estimate the illumination footprint independently of particle contrast.
    smooth = ndimage.gaussian_filter(raw, 1.6)
    labels, number = ndimage.label(smooth > 0.60 * level)

    if not number:
        return None

    areas = np.bincount(labels.ravel())
    areas[0] = 0
    illuminated = ndimage.binary_fill_holes(
        labels == int(np.argmax(areas))
    )

    if illuminated.mean() < 0.20:
        return None

    clearance = ndimage.distance_transform_edt(
        np.pad(illuminated, 1, mode="constant")
    )[1:-1, 1:-1].astype(np.float32)

    # Normalized convolution prevents the stationary dark beam rim from
    # entering the background estimate.
    width = int(round(2.0 * np.clip(26.0 / pixel_nm, 8.0, 40.0))) | 1
    weight = illuminated.astype(np.float32)
    background = raw * weight

    for _ in range(3):
        background = ndimage.uniform_filter(
            background, size=width, mode="constant"
        )
        weight = ndimage.uniform_filter(
            weight, size=width, mode="constant"
        )

    background /= np.maximum(weight, 1e-6)

    margin = max(10.0, 0.046 * min(raw.shape))
    mask = (
        (clearance > margin)
        & (background > 0.80 * level)
        & (background < 1.18 * level)
    )

    if mask.mean() < 0.15:
        return None

    contrast = np.zeros_like(raw)
    contrast[illuminated] = (
        1.0
        - raw[illuminated]
        / np.maximum(background[illuminated], 0.25 * level)
    )

    return _Frame(
        center.copy(), pixel_nm, contrast, mask, clearance,
        float(level), float(exposure),
    )


def _registration_spectrum(frame):
    # Suppress low-frequency illumination and high-frequency shot noise.
    # The taper vanishes inside the illuminated footprint, before its rim.
    image = frame.image
    pixel = frame.pixel_nm
    fine = ndimage.gaussian_filter(image, max(0.70, 1.2 / pixel))
    coarse = ndimage.gaussian_filter(image, max(2.5, 5.5 / pixel))
    band = fine - coarse

    values = band[frame.mask]
    baseline = float(np.median(values))
    sigma = _mad(values)

    if sigma < 1e-9:
        return None

    margin = max(10.0, 0.046 * min(image.shape))
    taper = np.clip(
        (frame.clearance - margin) / (0.075 * min(image.shape)),
        0.0, 1.0,
    )
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    taper *= frame.mask

    band = np.clip(band - baseline, -9.0 * sigma, 9.0 * sigma)
    return fft.rfft2(band * taper)


def _image_shift(reference, moving, reference_spectrum=None):
    """Return the camera displacement in nm that aligns moving to reference."""
    if reference.image.shape != moving.image.shape:
        return None

    if abs(reference.pixel_nm / moving.pixel_nm - 1.0) > 0.005:
        return None

    first = reference_spectrum
    if first is None:
        first = _registration_spectrum(reference)

    second = _registration_spectrum(moving)
    if first is None or second is None:
        return None

    cross = first * np.conjugate(second)
    magnitude = np.abs(cross)

    # Partial whitening retains the particle-scale signal when individual
    # high-frequency Fourier components contain mostly shot noise.
    floor = max(float(magnitude.mean()) * 0.04, 1e-12)
    cross /= np.sqrt(magnitude + floor)
    correlation = fft.irfft2(cross, s=reference.image.shape)

    peak_index = np.unravel_index(
        int(np.argmax(correlation)), correlation.shape
    )
    peak = float(correlation[peak_index])
    rms = float(np.sqrt(np.mean(correlation ** 2)))

    if not np.isfinite(peak) or peak < 7.0 * max(rms, 1e-12):
        return None

    shift = np.asarray(peak_index, dtype=float)

    # Local parabolic interpolation avoids integer-pixel rounding of the
    # rotation and scale calibration.
    for axis, length in enumerate(correlation.shape):
        left = list(peak_index)
        right = list(peak_index)
        left[axis] = (left[axis] - 1) % length
        right[axis] = (right[axis] + 1) % length

        a = float(correlation[tuple(left)])
        b = float(correlation[tuple(right)])
        curvature = a - 2.0 * peak + b

        if curvature < -1e-12:
            shift[axis] += float(np.clip(
                0.5 * (a - b) / curvature, -0.5, 0.5
            ))

        if shift[axis] > length / 2.0:
            shift[axis] -= length

    return shift[::-1] * reference.pixel_nm


def _fit_rigid(deltas, shifts):
    if len(deltas) < 3:
        return None

    design = np.asarray(deltas, dtype=float)
    observed = np.asarray(shifts, dtype=float)

    if np.linalg.matrix_rank(design) < 2:
        return None

    lengths = np.linalg.norm(design, axis=1)
    ratios = np.linalg.norm(observed, axis=1) / lengths

    if np.any(np.abs(ratios - 1.0) > 0.05):
        return None

    affine = np.linalg.lstsq(design, observed, rcond=None)[0]
    singular = np.linalg.svd(affine, compute_uv=False)

    if (
        singular.min() < 0.95
        or singular.max() > 1.05
        or singular.max() - singular.min() > 0.06
    ):
        return None

    # Orthogonal Procrustes permits the physical camera reflection while
    # prohibiting independent axis scales and shear.
    u, _, vt = np.linalg.svd(design.T @ observed)
    rotation = u @ vt
    gain = float(
        np.sum((design @ rotation) * observed) / np.sum(design ** 2)
    )

    if not 0.95 <= gain <= 1.05:
        return None

    matrix = gain * rotation
    residuals = np.linalg.norm(design @ matrix - observed, axis=1)

    if np.any(residuals > np.maximum(4.0, 0.045 * lengths)):
        return None

    return matrix, float(np.sqrt(np.mean(residuals ** 2)))


def _calibrate(reference, move_to, acquire, step):
    spectrum = _registration_spectrum(reference)
    if spectrum is None:
        return None

    deltas = []
    shifts = []

    for axis in range(2):
        for direction in (1.0, -1.0):
            target = reference.center.copy()
            target[axis] += direction * step
            actual = move_to(target)
            frame = acquire(actual, reference.image.shape[0])

            if frame is None:
                continue

            delta = frame.center - reference.center
            distance = float(np.linalg.norm(delta))

            if distance < 0.65 * step:
                continue

            shift = _image_shift(reference, frame, spectrum)
            if shift is None:
                continue

            if abs(np.linalg.norm(shift) / distance - 1.0) > 0.05:
                continue

            deltas.append(delta)
            shifts.append(shift)

    fit = _fit_rigid(deltas, shifts)
    if fit is None:
        return None

    return fit[0], len(deltas), fit[1]


def _noise_level(frame):
    image = frame.image
    mask = frame.mask

    difference = 0.5 * (
        image[:-1, :-1] - image[1:, :-1]
        - image[:-1, 1:] + image[1:, 1:]
    )
    valid = (
        mask[:-1, :-1] & mask[1:, :-1]
        & mask[:-1, 1:] & mask[1:, 1:]
    )
    measured = _mad(difference[valid])

    return max(measured, 0.65 / math.sqrt(max(frame.level, 1.0)))


def _local_candidates(response, valid, shot_noise, radius):
    # Each support-film neighborhood establishes its own noise floor.
    # Overlapping statistics windows avoid discontinuities at block edges.
    height, width = response.shape
    block = max(48, int(round(18.0 * radius)))
    padding = max(8, block // 4)

    maxima = ndimage.maximum_filter(response, size=5, mode="nearest")
    candidates = (
        valid
        & (response == maxima)
        & (response > 5.25 * shot_noise)
    )

    results = []

    for y0 in range(0, height, block):
        y1 = min(height, y0 + block)
        ya = max(0, y0 - padding)
        yb = min(height, y1 + padding)

        for x0 in range(0, width, block):
            x1 = min(width, x0 + block)
            local = candidates[y0:y1, x0:x1]

            if not local.any():
                continue

            xa = max(0, x0 - padding)
            xb = min(width, x1 + padding)

            neighborhood = response[ya:yb, xa:xb]
            sample = neighborhood[valid[ya:yb, xa:xb]]

            if sample.size < 100:
                continue

            baseline = float(np.median(sample))
            sigma = max(_mad(sample), shot_noise, 1e-9)

            ys, xs = np.nonzero(local)
            ys += y0
            xs += x0

            amplitudes = response[ys, xs] - baseline
            snr = amplitudes / sigma
            keep = snr >= 5.25

            if keep.any():
                results.append(np.column_stack((
                    xs[keep], ys[keep], amplitudes[keep], snr[keep],
                )))

    if not results:
        return np.empty((0, 4), dtype=float)

    return np.vstack(results)


def _detect(frame):
    image = frame.image
    pixel = frame.pixel_nm
    noise = _noise_level(frame)
    height, width = image.shape

    angles = np.arange(16) * (2.0 * math.pi / 16.0)
    cosines = np.cos(angles)
    sines = np.sin(angles)

    # A three-pixel minimum radius excludes the smallest phase-grain
    # maxima. Successive pyramid levels sample radii in sqrt(2) steps.
    sigma = 3.0 / 1.92
    fine = ndimage.gaussian_filter(image, sigma)
    middle = ndimage.gaussian_filter(fine, sigma)

    max_radius = min(48.0 / pixel, 0.055 * min(image.shape))
    stride = 1
    candidates = []

    while min(fine.shape) >= 32 and 3.0 * stride <= max_radius:
        coarse = ndimage.gaussian_filter(
            middle, math.sqrt(2.0) * sigma
        )
        coarser = ndimage.gaussian_filter(coarse, 2.0 * sigma)

        mask = frame.mask[::stride, ::stride]
        clearance = frame.clearance[::stride, ::stride]

        for inner, outer, blur in (
            (fine, coarse, sigma),
            (middle, coarser, math.sqrt(2.0) * sigma),
        ):
            radius = 1.92 * blur
            radius_px = radius * stride

            if radius_px > max_radius:
                continue

            valid = mask & (clearance > 2.65 * radius_px)
            if valid.sum() < 200:
                continue

            response = inner - outer
            shot_noise = 0.189235 * noise / (blur * stride)
            peaks = _local_candidates(
                response, valid, shot_noise, radius
            )

            if not len(peaks):
                continue

            xs = peaks[:, 0].astype(int)
            ys = peaks[:, 1].astype(int)
            strengths = peaks[:, 2]
            snr = peaks[:, 3]

            # Reject elongated ridges using the two principal curvatures
            # of the scale-matched response.
            h = max(1, int(round(0.65 * radius)))
            center_response = response[ys, xs]

            hxx = (
                2.0 * center_response
                - response[ys, xs - h]
                - response[ys, xs + h]
            )
            hyy = (
                2.0 * center_response
                - response[ys - h, xs]
                - response[ys + h, xs]
            )
            hxy = 0.25 * (
                response[ys + h, xs + h]
                - response[ys + h, xs - h]
                - response[ys - h, xs + h]
                + response[ys - h, xs - h]
            )

            trace = hxx + hyy
            anisotropy = np.sqrt((hxx - hyy) ** 2 + 4.0 * hxy ** 2)
            round_peak = (trace > 0.0) & (anisotropy < 0.60 * trace)

            if not round_peak.any():
                continue

            xs = xs[round_peak]
            ys = ys[round_peak]
            strengths = strengths[round_peak]
            snr = snr[round_peak]

            # A compact dark core must be surrounded by brighter material
            # in nearly every direction. A carbon step fails this test.
            rx = xs[:, None] + 1.90 * radius * cosines
            ry = ys[:, None] + 1.90 * radius * sines

            ring = ndimage.map_coordinates(
                inner, [ry, rx], order=1, mode="nearest"
            )
            differences = inner[ys, xs, None] - ring

            accept = (
                ((differences > 0.55 * strengths[:, None]).sum(axis=1) >= 13)
                & (np.median(differences, axis=1) > 1.05 * strengths)
            )

            for x, y, strength, significance in zip(
                xs[accept], ys[accept], strengths[accept], snr[accept]
            ):
                margin = max(1, int(round(0.75 * radius)))
                patch = response[
                    y - margin:y + margin + 1,
                    x - margin:x + margin + 1,
                ]

                if patch.shape != (2 * margin + 1, 2 * margin + 1):
                    continue

                weights = np.maximum(
                    patch - response[y, x] + 0.65 * strength, 0.0
                )
                total = float(weights.sum())

                if total <= 0:
                    continue

                yy, xx = np.indices(patch.shape)
                dx = float(np.sum(weights * (xx - margin)) / total)
                dy = float(np.sum(weights * (yy - margin)) / total)

                if math.hypot(dx, dy) > 0.65 * radius:
                    continue

                candidates.append((
                    (float(x) + dx) * stride,
                    (float(y) + dy) * stride,
                    radius_px,
                    float(significance),
                ))

        fine = coarse[::2, ::2]
        middle = coarser[::2, ::2]
        stride *= 2

    if not candidates:
        return _Tile(
            frame.center, pixel, frame.mask,
            np.empty((0, 4), dtype=float),
        )

    peaks = np.asarray(candidates, dtype=float)
    peaks = peaks[np.argsort(-peaks[:, 3])]

    # Merge only multiple filter-scale responses within the same image.
    tree = cKDTree(peaks[:, :2])
    selected = np.zeros(len(peaks), dtype=bool)
    suppressed = np.zeros(len(peaks), dtype=bool)

    for i, peak in enumerate(peaks):
        if suppressed[i]:
            continue

        neighbors = tree.query_ball_point(
            peak[:2], 1.20 * peak[2]
        )

        if selected[neighbors].any():
            continue

        selected[i] = True
        suppressed[neighbors] = True

    peaks = peaks[selected].copy()
    origin = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    peaks[:, :2] = (peaks[:, :2] - origin) * pixel
    peaks[:, 2] *= pixel

    return _Tile(frame.center, pixel, frame.mask, peaks)


def _threshold(tile, minimum):
    return tile._replace(peaks=tile.peaks[tile.peaks[:, 3] >= minimum])


def _visible(tile, offsets):
    height, width = tile.mask.shape
    origin = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    pixels = np.rint(offsets / tile.pixel_nm + origin).astype(int)

    x, y = pixels.T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = np.zeros(len(pixels), dtype=bool)
    result[inside] = tile.mask[y[inside], x[inside]]
    return result


def _matches(first, second, shift, tolerance):
    # The displacement comes exclusively from image registration or the
    # independently calibrated stage transform.
    a = first.xy
    b = second.xy + shift

    visible_a = _visible(second, a - shift)
    visible_b = _visible(first, b)
    possible = int(visible_a.sum() + visible_b.sum())

    if not len(a) or not len(b):
        return 0, possible, np.empty(0, dtype=int)

    distances, nearest = cKDTree(b).query(a)
    _, reverse = cKDTree(a).query(b)

    matched = np.flatnonzero(
        visible_a
        & visible_b[nearest]
        & (distances <= tolerance)
        & (reverse[nearest] == np.arange(len(a)))
    )

    return 2 * len(matched), possible, matched


def _pilot_choice(brackets):
    best = None

    for threshold in (5.25, 6.0, 7.0, 8.5, 10.0):
        choices = []

        for defocus, first, repeat, moved, shift in brackets:
            a = _threshold(first, threshold)
            b = _threshold(repeat, threshold)

            repeated, possible, indices = _matches(
                a, b, np.zeros(2), max(3.5, 3.0 * a.pixel_nm)
            )
            repeat_fraction = repeated / max(1, possible)

            shifted_fraction = 0.0
            shifted_possible = 0

            if moved is not None and shift is not None:
                c = _threshold(moved, threshold)
                matched, shifted_possible, _ = _matches(
                    a, c, shift, max(4.5, 3.5 * a.pixel_nm)
                )
                shifted_fraction = matched / max(1, shifted_possible)

            median_snr = (
                float(np.median(a.peaks[indices, 3]))
                if len(indices) else 0.0
            )

            density = 0.5 * (
                len(a.xy) / a.area + len(b.xy) / b.area
            )

            reliable = (
                possible >= 8
                and shifted_possible >= 6
                and repeat_fraction >= 0.80
                and shifted_fraction >= 0.80
            )

            choices.append({
                "focus": defocus,
                "tile": a,
                "threshold": threshold,
                "repeat": repeat_fraction,
                "shifted": shifted_fraction,
                "density": density,
                "snr": median_snr,
                "verified": reliable,
                "confirmed": a._replace(peaks=a.peaks[indices]),
                "score": (
                    repeat_fraction
                    * median_snr
                    * (0.5 + 0.5 * shifted_fraction)
                ),
            })

        if not choices:
            continue

        densities = np.asarray([c["density"] for c in choices])
        mean_density = float(densities.mean())
        disagreement = (
            float(np.ptp(densities)) / max(mean_density, 1e-12)
            if len(densities) > 1 else 1.0
        )
        density_ok = (
            len(choices) >= 2
            and mean_density > 0.0
            and disagreement <= 0.30
        )

        for choice in choices:
            choice["focus_disagreement"] = disagreement
            choice["verified"] = choice["verified"] and density_ok

        verified = [c for c in choices if c["verified"]]

        if verified:
            # Stop at the lowest threshold that passes both physical checks.
            return max(verified, key=lambda c: c["score"])

        candidate = max(
            choices,
            key=lambda c: (
                min(c["repeat"], c["shifted"]),
                c["score"],
            ),
        )

        quality = (
            min(candidate["repeat"], candidate["shifted"])
            + 0.20 * candidate["repeat"]
            - 0.15 * min(disagreement, 1.0)
        )

        if best is None or quality > best[0]:
            best = (quality, candidate)

    return best[1] if best is not None else None


def _targets(lower, upper, diameter):
    extent = upper - lower
    dimensions = np.maximum(
        1, np.ceil(extent / (0.685 * diameter)).astype(int)
    )
    pitch = extent / dimensions

    nx, ny = map(int, dimensions)
    xs = lower[0] + (np.arange(nx) + 0.5) * pitch[0]
    ys = lower[1] + (np.arange(ny) + 0.5) * pitch[1]

    return [
        np.array([xs[column], ys[row]])
        for row in range(ny)
        for column in (
            range(nx) if row % 2 == 0
            else range(nx - 1, -1, -1)
        )
    ]


def _owners(points, tiles, matrix):
    # Assign each specimen position to exactly one illuminated tile.
    # Ties are resolved deterministically by acquisition order.
    owner = np.full(len(points), -1, dtype=int)
    best_distance = np.full(len(points), np.inf)

    for i, tile in enumerate(tiles):
        delta = points - tile.center
        distance = np.sum(delta ** 2, axis=1)
        nearer = distance < best_distance

        if not nearer.any():
            continue

        indices = np.flatnonzero(nearer)
        visible = _visible(tile, delta[indices] @ matrix)
        indices = indices[visible]

        owner[indices] = i
        best_distance[indices] = distance[indices]

    return owner


def _density_summary(tiles, region_area, gain):
    densities = np.asarray([
        len(tile.xy) * gain ** 2 / tile.area for tile in tiles
    ])
    median = float(np.median(densities))
    estimate = median * region_area

    typical_count = float(np.median([len(tile.xy) for tile in tiles]))
    scatter = _mad(densities) / max(median, 1e-12)

    # Allow the sampling variation expected for a finite particle count.
    limit = max(0.28, 2.2 / math.sqrt(max(typical_count, 1.0)))
    outlier_limit = max(0.55, 4.0 / math.sqrt(max(typical_count, 1.0)))

    if median > 0.0:
        outliers = int(np.sum(
            np.abs(densities - median) > outlier_limit * median
        ))
        consistent = (
            scatter <= limit
            and outliers <= max(1, len(tiles) // 6)
        )
    else:
        consistent = bool(np.all(densities == 0.0))

    return estimate, scatter, consistent


def _evaluate(tiles, matrix, lower, upper):
    inverse = np.linalg.inv(matrix)
    gain = math.sqrt(abs(float(np.linalg.det(matrix))))
    extent = upper - lower
    region_area = float(np.prod(extent))

    density_count, scatter, density_ok = _density_summary(
        tiles, region_area, gain
    )

    gx = lower[0] + (np.arange(112) + 0.5) * extent[0] / 112
    gy = lower[1] + (np.arange(112) + 0.5) * extent[1] / 112
    xx, yy = np.meshgrid(gx, gy)
    grid = np.column_stack((xx.ravel(), yy.ravel()))

    grid_owners = _owners(grid, tiles, matrix)
    uncovered = grid[grid_owners < 0]
    coverage = float(np.mean(grid_owners >= 0))

    count = 0

    for i, tile in enumerate(tiles):
        points = tile.xy @ inverse + tile.center
        inside = np.all((points >= lower) & (points < upper), axis=1)
        points = points[inside]

        if len(points):
            count += int(np.sum(_owners(points, tiles, matrix) == i))

    repeated = 0
    possible = 0

    for i, j in combinations(range(len(tiles)), 2):
        first, second = tiles[i], tiles[j]
        delta = second.center - first.center

        if np.linalg.norm(delta) * gain > (
            1.05 * max(first.diameter, second.diameter)
        ):
            continue

        shift = delta @ matrix
        tolerance = max(
            7.0, 4.0 * max(first.pixel_nm, second.pixel_nm)
        )
        matched, observations, _ = _matches(
            first, second, shift, tolerance
        )
        repeated += matched
        possible += observations

    overlap = repeated / max(1, possible)
    disagreement = abs(count - density_count) / max(1.0, density_count)

    reliable = (
        coverage >= 0.975
        and (len(tiles) == 1 or (possible >= 8 and overlap >= 0.80))
        and density_ok
        and disagreement <= 0.20
    )

    diagnostics = {
        "tiles": int(len(tiles)),
        "coverage_fraction": round(coverage, 4),
        "overlap_redetection": round(overlap, 4),
        "overlap_observations": int(possible),
        "density_count": round(float(density_count), 2),
        "density_scatter": round(float(scatter), 4),
        "density_disagreement": round(float(disagreement), 4),
        "exclusive_count": int(count),
        "stage_to_camera": matrix.tolist(),
        "measured_gain": round(gain, 6),
    }

    return {
        "count": int(count if reliable else round(density_count)),
        "reliable": bool(reliable),
        "diagnostics": diagnostics,
    }, uncovered


def run(microscope, **params) -> dict:
    region = np.asarray(params["region_nm"], dtype=float)

    if region.shape != (4,) or not np.isfinite(region).all():
        raise ValueError("region_nm must contain four finite coordinates")

    lower = np.minimum(region[:2], region[2:])
    upper = np.maximum(region[:2], region[2:])
    extent = upper - lower

    if np.any(extent <= 0):
        return {"count": 0, "reliable": True}

    center = 0.5 * (lower + upper)
    region_area = float(np.prod(extent))

    stage = microscope.specimen.stage
    optics = microscope.optics
    focus = optics.focusing.tem
    magnification = optics.magnification

    original_position = stage.position
    initial_x = float(original_position.x)
    initial_y = float(original_position.y)
    initial_a = getattr(original_position, "a", 0.0)
    initial_mag = magnification.value
    initial_focus = float(focus.defocus)

    available = [
        value for value in magnification.available_values
        if value.nominal > 0
    ]

    def set_magnification(nominal):
        selected = min(
            available,
            key=lambda value: abs(math.log(value.nominal / nominal)),
        )
        if magnification.value.nominal != selected.nominal:
            magnification.value = selected

    def move_to(target):
        stage.absolute_move(StagePosition(
            x=float(target[0]) * 1e-9,
            y=float(target[1]) * 1e-9,
            a=0.0,
        ))
        position = stage.position
        return np.array([
            float(position.x) * 1e9,
            float(position.y) * 1e9,
        ])

    exposure = {512: 0.065, 1024: 0.25}
    image_count = 0

    def acquire(actual_center, size):
        nonlocal image_count

        dose = exposure[size]

        for attempt in range(4):
            image = microscope.acquisition.acquire_camera_image(
                CameraType.BM_CETA, int(size), float(dose)
            )
            image_count += 1

            raw = np.asarray(image.data, dtype=np.float32)
            pixel_nm = float(image.metadata.binary_result.pixel_size.x) * 1e9

            if not np.isfinite(pixel_nm) or pixel_nm <= 0:
                raise ValueError("Invalid camera pixel size")

            raw = np.where(np.isfinite(raw), raw, 0.0)
            positive = raw[raw > 0]
            level = (
                float(np.percentile(positive, 85))
                if positive.size >= 0.10 * raw.size else 0.0
            )
            clipped = float(np.mean(raw >= 65530.0))

            if clipped > 0.0005 or level > 54000.0:
                factor = (
                    0.45 if clipped > 0.01
                    else min(0.80, 39000.0 / max(level, 1.0))
                )
            elif level < 30000.0:
                factor = min(4.0, 40000.0 / max(level, 1.0))
            else:
                factor = 1.0

            updated = float(np.clip(dose * factor, 0.002, 0.25))

            if (
                attempt < 3
                and abs(updated - dose) > max(0.0001, 0.04 * dose)
            ):
                dose = updated
                continue

            exposure[size] = dose

            if level < 5000.0 or clipped > 0.002:
                return None

            return _prepare(
                raw, pixel_nm, actual_center, dose, level
            )

        return None

    def pilot_bracket(target, focus_values, step, matrix):
        actual = move_to(target)
        pairs = []

        for defocus in focus_values:
            focus.defocus = float(defocus)
            first = acquire(actual, 1024)
            repeat = acquire(actual, 1024)

            if first is None or repeat is None:
                continue

            pairs.append((
                defocus, first, _detect(first), _detect(repeat)
            ))

        if not pairs:
            return None

        shifted_target = actual.copy()
        shifted_target[0] += step
        shifted_actual = move_to(shifted_target)
        brackets = []

        for defocus, reference, first, repeat in pairs:
            focus.defocus = float(defocus)
            shifted_frame = acquire(shifted_actual, 1024)
            moved = None
            shift = None

            if shifted_frame is not None:
                measured = _image_shift(reference, shifted_frame)
                delta = shifted_frame.center - reference.center
                distance = float(np.linalg.norm(delta))

                if (
                    measured is not None
                    and distance > 0.65 * step
                    and abs(np.linalg.norm(measured) / distance - 1.0)
                    <= 0.05
                ):
                    consistent = (
                        matrix is None
                        or np.linalg.norm(measured - delta @ matrix)
                        <= max(5.0, 0.045 * distance)
                    )

                    if consistent:
                        shift = measured
                        moved = _detect(shifted_frame)

            brackets.append((defocus, first, repeat, moved, shift))

        return _pilot_choice(brackets)

    best_pilot = None
    best_quality = -1.0
    best_calibration = None
    best_mag = None
    best_exposure = None
    low_coverage = False

    try:
        set_magnification(59000.0)

        # First measure both stage axes with inexpensive binned frames.
        # Backtrack to a different specimen area, shorter movements and
        # full-resolution registration if the first pilot is inconclusive.
        for attempt in range(2):
            if attempt == 1 and low_coverage:
                set_magnification(80000.0)
                exposure[512] = 0.09
                exposure[1024] = 0.25

            target = (
                center.copy() if attempt == 0
                else center - 0.24 * extent
            )

            size = 512 if attempt == 0 else 1024
            focus.defocus = -1.5e-6
            actual = move_to(target)
            reference = acquire(actual, size)

            if reference is None:
                low_coverage = True
                continue

            detector_span = reference.pixel_nm * min(reference.mask.shape)
            illuminated_fraction = float(reference.mask.mean())

            if illuminated_fraction < 0.35:
                low_coverage = True
                if attempt == 0:
                    continue

            step = min(
                200.0 if attempt == 0 else 145.0,
                0.21 * detector_span,
            )

            calibration = _calibrate(
                reference, move_to, acquire, step
            )
            matrix = calibration[0] if calibration is not None else None

            # Mild underfocus limits support-film phase amplification.
            focus_values = (
                (-0.65e-6, -1.5e-6)
                if attempt == 0
                else (-0.9e-6, -1.85e-6)
            )

            choice = pilot_bracket(
                target, focus_values, step, matrix
            )

            if choice is None:
                low_coverage = True
                continue

            choice["illumination"] = illuminated_fraction
            choice["level"] = reference.level

            quality = (
                2.0 * float(choice["verified"])
                + float(calibration is not None)
                + choice["repeat"]
                + choice["shifted"]
                - 0.25 * min(choice["focus_disagreement"], 1.0)
            )

            if quality > best_quality:
                best_quality = quality
                best_pilot = choice
                best_calibration = calibration
                best_mag = magnification.value
                best_exposure = exposure.copy()

            if choice["verified"] and calibration is not None:
                break

        if best_pilot is None:
            return {
                "count": 0,
                "reliable": False,
                "diagnostics": {
                    "reason": (
                        "No usable illuminated interior after dose, "
                        "magnification and specimen-position adjustments"
                    ),
                    "image_batches": int(image_count),
                },
            }

        if magnification.value.nominal != best_mag.nominal:
            magnification.value = best_mag

        exposure.update(best_exposure)
        focus.defocus = float(best_pilot["focus"])

        pilot = best_pilot["tile"]
        threshold = best_pilot["threshold"]
        calibration = best_calibration
        matrix = calibration[0] if calibration is not None else None
        gain = (
            math.sqrt(abs(float(np.linalg.det(matrix))))
            if matrix is not None else 1.0
        )
        diameter = pilot.diameter / gain

        diagnostics = {
            "pixel_size_nm": float(pilot.pixel_nm),
            "illuminated_diameter_nm": round(float(diameter), 3),
            "illuminated_fraction": round(float(pilot.mask.mean()), 4),
            "defocus_nm": round(float(best_pilot["focus"] * 1e9), 3),
            "exposure_s": round(float(exposure[1024]), 5),
            "pilot_detections": int(len(pilot.xy)),
            "pilot_repeat_redetection": round(best_pilot["repeat"], 4),
            "pilot_shift_redetection": round(best_pilot["shifted"], 4),
            "pilot_median_snr": round(best_pilot["snr"], 3),
            "focus_density_disagreement": round(
                best_pilot["focus_disagreement"], 4
            ),
            "detection_threshold": float(threshold),
            "accepted_registrations": (
                int(calibration[1]) if calibration is not None else 0
            ),
            "registration_rms_nm": (
                round(calibration[2], 4)
                if calibration is not None else None
            ),
            "image_size": 1024,
        }

        targets = _targets(lower, upper, diameter)
        tiles = []
        requested = []

        def add_tile(target, require_repeat=False):
            target = np.asarray(target, dtype=float)

            if any(
                np.linalg.norm(target - previous) < 0.025 * diameter
                for previous in requested
            ):
                return False

            if np.linalg.norm(target - pilot.center) < 0.025 * diameter:
                tile = (
                    best_pilot["confirmed"] if require_repeat else pilot
                )
            else:
                actual = move_to(target)
                frame = acquire(actual, 1024)

                if frame is None:
                    # Reposition within the intended cell before abandoning
                    # a field with inadequate illumination.
                    offset = np.array([0.06 * diameter, 0.0])
                    actual = move_to(target + offset)
                    frame = acquire(actual, 1024)

                if frame is None:
                    return False

                tile = _threshold(_detect(frame), threshold)

                if require_repeat:
                    repeat_frame = acquire(actual, 1024)

                    if repeat_frame is None:
                        return False

                    repeat = _threshold(_detect(repeat_frame), threshold)
                    _, _, matched = _matches(
                        tile, repeat, np.zeros(2),
                        max(3.5, 3.0 * tile.pixel_nm),
                    )
                    tile = tile._replace(peaks=tile.peaks[matched])

            tiles.append(tile)
            requested.append(target.copy())
            return True

        if matrix is None or not best_pilot["verified"]:
            # Without a rigid transform or stable pilot, estimate density
            # from independently sampled fields. Require repeat confirmation
            # when the pilot itself failed its detection checks.
            if len(targets) > 7:
                indices = np.unique(
                    np.rint(np.linspace(0, len(targets) - 1, 7)).astype(int)
                )
                sample_targets = [targets[i] for i in indices]
            else:
                sample_targets = targets

            for target in sample_targets:
                add_tile(target, require_repeat=not best_pilot["verified"])

            if not tiles:
                tiles = [best_pilot["confirmed"]]

            estimate, scatter, _ = _density_summary(
                tiles, region_area, gain
            )

            diagnostics.update({
                "tiles": int(len(tiles)),
                "density_count": round(float(estimate), 2),
                "density_scatter": round(float(scatter), 4),
                "estimate_method": "median illuminated-field density",
                "reason": (
                    "Independent stage registration or repeated-particle "
                    "verification remained inconclusive after recalibration"
                ),
                "image_batches": int(image_count),
            })

            return {
                "count": int(round(estimate)),
                "reliable": False,
                "diagnostics": diagnostics,
            }

        for target in targets:
            add_tile(target)

        if not tiles:
            tiles = [pilot]

        result, uncovered = _evaluate(
            tiles, matrix, lower, upper
        )

        # Measure actual coverage instead of assuming a centered circular
        # beam. Fill the largest remaining gaps with additional fields.
        for _ in range(3):
            if (
                result["diagnostics"]["coverage_fraction"] >= 0.975
                or not len(uncovered)
            ):
                break

            tree = cKDTree(uncovered)
            neighbors = tree.query_ball_point(
                uncovered, 0.24 * diameter, return_length=True
            )
            target = uncovered[int(np.argmax(neighbors))]

            if not add_tile(target):
                break

            result, uncovered = _evaluate(
                tiles, matrix, lower, upper
            )

        result["diagnostics"].update(diagnostics)
        result["diagnostics"]["image_batches"] = int(image_count)

        if result["reliable"]:
            result["diagnostics"]["estimate_method"] = (
                "exclusive illuminated Voronoi cells"
            )
        else:
            result["diagnostics"].update({
                "estimate_method": "median illuminated-field density",
                "reason": (
                    "Raster coverage, overlap re-detection or independent "
                    "density verification failed"
                ),
            })

        return result

    finally:
        try:
            stage.absolute_move(StagePosition(
                x=initial_x,
                y=initial_y,
                a=initial_a,
            ))
        finally:
            try:
                if magnification.value.nominal != initial_mag.nominal:
                    magnification.value = initial_mag
            finally:
                focus.defocus = initial_focus
