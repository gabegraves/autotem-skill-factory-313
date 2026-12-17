import math
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": (
        "Count particles in a rectangular specimen region using illuminated "
        "interior masks, focus calibration, overlapping bright-field TEM "
        "images, measured stage-to-camera registration and spatial "
        "deduplication."
    ),
    "parameters": {},
}


class _Tile(NamedTuple):
    center: np.ndarray
    xy: np.ndarray
    radii: np.ndarray
    strengths: np.ndarray
    mask: np.ndarray
    pixel_nm: float
    diameter_nm: float
    excess: float


def _mad(values):
    if not values.size:
        return 0.0
    median = np.median(values)
    return float(np.median(np.abs(values - median)) / 0.67448975)


def _acquire(microscope, size, exposure):
    exposure = float(exposure)

    for attempt in range(4):
        image = microscope.acquisition.acquire_camera_image(
            CameraType.BM_CETA, int(size), exposure
        )
        raw = np.asarray(image.data, dtype=np.float32)
        pixel_nm = float(image.metadata.binary_result.pixel_size.x) * 1e9

        if not np.isfinite(pixel_nm) or pixel_nm <= 0:
            raise ValueError("Invalid camera pixel size")

        raw = np.where(np.isfinite(raw), raw, 0.0)
        positive = raw[raw > 0]

        if positive.size < 0.025 * raw.size:
            level = 0.0
        else:
            level = float(np.percentile(positive, 98))

        clipped = float(np.mean(raw >= 65530.0))

        if clipped > 0.0005 or level > 60000.0:
            factor = 0.35 if clipped > 0.01 else 42000.0 / level
        elif level < 10000.0:
            factor = min(4.0, 35000.0 / max(level, 1.0))
        else:
            return raw, pixel_nm, exposure

        updated = float(np.clip(exposure * factor, 0.002, 0.25))

        if attempt == 3 or abs(updated - exposure) < 0.0001:
            if level < 1000.0 or clipped > 0.005:
                return None, pixel_nm, exposure
            return raw, pixel_nm, exposure

        exposure = updated


def _flat_field(raw, pixel_nm):
    positive = raw[raw > 0]
    if positive.size < 0.025 * raw.size:
        return None

    level = float(np.percentile(positive, 95))
    if level <= 0:
        return None

    smooth = ndimage.gaussian_filter(raw, 1.2)
    illuminated = smooth > 0.5 * level

    labels, number = ndimage.label(illuminated)
    if not number:
        return None

    areas = np.bincount(labels.ravel())
    areas[0] = 0
    illuminated = ndimage.binary_fill_holes(
        labels == int(np.argmax(areas))
    )

    diameter = 2.0 * math.sqrt(illuminated.sum() / math.pi)
    if diameter < 48:
        return None

    # Include the detector boundary when measuring usable clearance.
    clearance = ndimage.distance_transform_edt(
        np.pad(illuminated, 1, mode="constant")
    )[1:-1, 1:-1].astype(np.float32)

    erosion = max(5.0, 0.04 * diameter)

    # Normalized convolution prevents dark corners from depressing the
    # background estimate. Three box passes approximate a wide Gaussian.
    width = int(round(2.0 * np.clip(40.0 / pixel_nm, 8.0, 48.0)))
    width = max(5, width | 1)

    weight = illuminated.astype(np.float32)
    background = raw * weight

    for _ in range(3):
        background = ndimage.uniform_filter(
            background, size=width, mode="constant"
        )
        weight = ndimage.uniform_filter(
            weight, size=width, mode="constant"
        )

    background /= np.maximum(weight, 1e-5)

    mask = (
        (clearance > erosion)
        & (smooth > 0.65 * level)
        & (background > 0.78 * level)
    )

    if mask.sum() < max(1024, 0.02 * raw.size):
        return None

    # Dark particles have positive contrast after normalization.
    contrast = np.zeros_like(raw)
    contrast[illuminated] = (
        1.0
        - raw[illuminated]
        / np.maximum(background[illuminated], 0.2 * level)
    )

    # A diagonal second difference removes slow illumination changes.
    # Its normalization preserves the standard deviation of white noise.
    difference = 0.5 * (
        contrast[:-1, :-1] - contrast[1:, :-1]
        - contrast[:-1, 1:] + contrast[1:, 1:]
    )
    good = (
        mask[:-1, :-1] & mask[1:, :-1]
        & mask[:-1, 1:] & mask[1:, 1:]
    )

    noise = _mad(difference[good])
    if noise <= 1e-9:
        noise = 1.0 / math.sqrt(max(level, 1.0))

    return contrast, mask, clearance, noise


def _detect_particles(raw, pixel_nm, center):
    prepared = _flat_field(raw, pixel_nm)
    if prepared is None:
        return None

    image, mask, clearance, noise = prepared
    height, width = image.shape

    diameter_nm = (
        2.0 * math.sqrt(float(mask.sum()) / math.pi) * pixel_nm
    )

    # Keep the pitch conservative when the illuminated disc extends
    # beyond opposite sides of the detector.
    diameter_nm = min(
        diameter_nm,
        0.96 * min(height, width) * pixel_nm,
    )

    angles = np.arange(24) * (2.0 * math.pi / 24.0)
    cosines = np.cos(angles)
    sines = np.sin(angles)

    sigma = 0.9
    fine = ndimage.gaussian_filter(image, sigma)
    middle = ndimage.gaussian_filter(fine, sigma)

    stride = 1
    candidates = []
    excess = 0.0
    max_radius = min(
        65.0 / pixel_nm,
        0.085 * min(image.shape),
    )

    while (
        min(fine.shape) >= 24
        and 1.92 * sigma * stride <= max_radius
    ):
        coarse = ndimage.gaussian_filter(
            middle, math.sqrt(2.0) * sigma
        )
        coarser = ndimage.gaussian_filter(coarse, 2.0 * sigma)

        interior = mask[::stride, ::stride]
        distance = clearance[::stride, ::stride]

        for inner, outer, blur in (
            (fine, coarse, sigma),
            (middle, coarser, math.sqrt(2.0) * sigma),
        ):
            radius = 1.92 * blur
            radius_px = radius * stride

            if radius_px > max_radius:
                continue

            valid = interior & (
                distance > max(2.5 * radius_px, 4.0 * blur * stride)
            )

            response = inner - outer
            sample = response[valid]

            if sample.size < 200:
                continue

            baseline = float(np.median(sample))
            band_noise = _mad(sample)

            # L2 norm of a difference of Gaussian kernels with a
            # two-to-one width ratio, in original detector pixels.
            shot_noise = 0.189235 * noise / (blur * stride)
            scale_noise = max(band_noise, shot_noise, 1e-9)

            if radius_px * pixel_nm <= 30.0:
                z = (sample - baseline) / max(shot_noise, 1e-9)
                variance = float(np.mean(np.clip(z, -20.0, 20.0) ** 2))
                excess = max(excess, variance)

            threshold = baseline + 4.75 * scale_noise
            maxima = ndimage.maximum_filter(
                response, size=5, mode="nearest"
            )

            ys, xs = np.nonzero(
                valid
                & (response > threshold)
                & (response == maxima)
            )

            if xs.size == 0:
                continue

            strengths = response[ys, xs] - baseline
            centers = inner[ys, xs]

            # Require a brighter annulus around each dark particle.
            # The clearance test keeps the whole annulus inside the beam.
            rx = xs[:, None] + 1.95 * radius * cosines
            ry = ys[:, None] + 1.95 * radius * sines

            ring = ndimage.map_coordinates(
                inner, [ry, rx], order=1, mode="nearest"
            )

            ring_inside = ndimage.map_coordinates(
                interior.astype(np.uint8),
                [ry, rx], order=0, mode="constant", cval=0,
            ).astype(bool)

            differences = centers[:, None] - ring

            accept = (
                ring_inside.all(axis=1)
                & (
                    (differences > 0.60 * strengths[:, None]).sum(axis=1)
                    >= 16
                )
                & (np.median(differences, axis=1) > strengths)
            )

            for x, y, strength in zip(
                xs[accept], ys[accept], strengths[accept]
            ):
                # Refine the centroid using only the local positive
                # response, without including a neighboring particle.
                margin = max(1, int(round(radius)))
                patch = response[
                    y - margin:y + margin + 1,
                    x - margin:x + margin + 1,
                ]

                if patch.shape != (2 * margin + 1, 2 * margin + 1):
                    continue

                weights = np.maximum(
                    patch - baseline - 0.35 * strength, 0.0
                )
                total = float(weights.sum())
                if total <= 0:
                    continue

                yy, xx = np.indices(patch.shape)
                dx = float((weights * (xx - margin)).sum() / total)
                dy = float((weights * (yy - margin)).sum() / total)

                if math.hypot(dx, dy) > 0.8 * radius:
                    continue

                score = float(
                    strength * math.sqrt(blur * stride) / noise
                )

                candidates.append((
                    score,
                    (float(x) + dx) * stride,
                    (float(y) + dy) * stride,
                    radius_px,
                ))

        fine = coarse[::2, ::2]
        middle = coarser[::2, ::2]
        stride *= 2

    if not candidates:
        return _Tile(
            center, np.empty((0, 2)), np.empty(0), np.empty(0),
            mask, pixel_nm, diameter_nm, excess,
        )

    candidates = np.asarray(candidates, dtype=float)
    candidates = candidates[np.argsort(-candidates[:, 0])]

    # Suppress repeated detections across adjacent filter scales.
    tree = cKDTree(candidates[:, 1:3])
    selected = np.zeros(len(candidates), dtype=bool)
    suppressed = np.zeros(len(candidates), dtype=bool)

    for i, candidate in enumerate(candidates):
        if suppressed[i]:
            continue

        neighbors = tree.query_ball_point(
            candidate[1:3], max(2.0, 1.15 * candidate[3])
        )

        if selected[neighbors].any():
            continue

        selected[i] = True
        suppressed[neighbors] = True

    particles = candidates[selected]
    origin = np.array([(width - 1) / 2.0, (height - 1) / 2.0])

    return _Tile(
        center,
        (particles[:, 1:3] - origin) * pixel_nm,
        particles[:, 3] * pixel_nm,
        particles[:, 0],
        mask,
        pixel_nm,
        diameter_nm,
        excess,
    )


def _visible(tile, offsets):
    height, width = tile.mask.shape
    pixels = np.rint(
        offsets / tile.pixel_nm
        + np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    ).astype(int)

    x, y = pixels.T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = np.zeros(len(pixels), dtype=bool)
    result[inside] = tile.mask[y[inside], x[inside]]
    return result


def _vote(first, second):
    delta = second.center - first.center
    distance = float(np.linalg.norm(delta))

    if distance < 25.0 or min(len(first.xy), len(second.xy)) < 3:
        return None

    # A specimen feature moves opposite the stage displacement in
    # camera coordinates. Vote using only measured particle centroids.
    a = first.xy[:180]
    b = second.xy[:180]
    translations = (a[:, None, :] - b[None, :, :]).reshape(-1, 2)

    lengths = np.linalg.norm(translations, axis=1)
    translations = translations[
        (lengths > 0.75 * distance)
        & (lengths < 1.25 * distance)
    ]

    if len(translations) < 3:
        return None

    tolerance = max(
        6.0, 3.0 * max(first.pixel_nm, second.pixel_nm)
    )

    votes = cKDTree(translations)
    counts = votes.query_ball_point(
        translations, tolerance, return_length=True
    )
    best = int(np.argmax(counts))

    if counts[best] < 3:
        return None

    members = votes.query_ball_point(translations[best], tolerance)
    shift = np.median(translations[members], axis=0)

    # Count distinct matches, so several candidates near a single
    # particle cannot create an apparently strong registration.
    tree = cKDTree(b)
    distances, indices = tree.query(a - shift)
    matched = np.flatnonzero(distances < tolerance)

    if len(matched) < 3:
        return None

    matched = matched[np.argsort(distances[matched])]
    _, unique = np.unique(indices[matched], return_index=True)
    matched = matched[unique]

    if len(matched) < 3:
        return None

    shift = np.median(a[matched] - b[indices[matched]], axis=0)

    visible_a = _visible(second, a - shift).sum()
    visible_b = _visible(first, b + shift).sum()
    overlap = 2.0 * len(matched) / max(1, visible_a + visible_b)

    if overlap < 0.32:
        return None

    return delta, shift, len(matched)


def _fit_mosaic(tiles):
    edges = []

    for i, j in combinations(range(len(tiles)), 2):
        first, second = tiles[i], tiles[j]
        distance = np.linalg.norm(second.center - first.center)
        diameter = min(first.diameter_nm, second.diameter_nm)

        if not 0.08 * diameter < distance < 0.82 * diameter:
            continue

        vote = _vote(first, second)
        if vote is not None:
            delta, shift, matches = vote
            edges.append((i, j, delta, shift, matches))

    if len(edges) < 2:
        return None

    deltas = np.asarray([edge[2] for edge in edges])
    shifts = np.asarray([edge[3] for edge in edges])
    weights = np.asarray([edge[4] for edge in edges], dtype=float)
    weights = np.minimum(weights, 30.0)

    tolerance = max(
        15.0, 0.022 * float(np.median([t.diameter_nm for t in tiles]))
    )

    best_score = -1.0
    best_members = None

    # Recover both axes from independent physical stage movements.
    # Reflections are allowed, but nearly parallel axes are not.
    for i, j in combinations(range(len(edges)), 2):
        design = deltas[[i, j]]
        denominator = np.prod(np.linalg.norm(design, axis=1))

        if abs(np.linalg.det(design)) < 0.45 * denominator:
            continue

        matrix = np.linalg.solve(design, shifts[[i, j]])
        singular = np.linalg.svd(matrix, compute_uv=False)

        if singular.min() < 0.75 or singular.max() > 1.25:
            continue

        residual = np.linalg.norm(deltas @ matrix - shifts, axis=1)
        members = residual < tolerance
        score = float(
            np.sum(weights[members] * (1.0 - residual[members] / tolerance))
        )

        if score > best_score:
            best_score = score
            best_members = members

    if best_members is None:
        return None

    members = best_members

    for _ in range(2):
        if np.linalg.matrix_rank(deltas[members]) < 2:
            return None

        w = np.sqrt(weights[members, None])
        matrix = np.linalg.lstsq(
            deltas[members] * w,
            shifts[members] * w,
            rcond=None,
        )[0]

        residual = np.linalg.norm(deltas @ matrix - shifts, axis=1)
        members = residual < tolerance

    singular = np.linalg.svd(matrix, compute_uv=False)
    if (
        singular.min() < 0.75
        or singular.max() > 1.25
        or np.linalg.matrix_rank(deltas[members]) < 2
    ):
        return None

    centers = np.asarray([tile.center for tile in tiles])
    inverse = np.linalg.inv(matrix)

    # Fit small residual stage-placement errors while keeping the
    # readback positions as the absolute specimen-coordinate reference.
    equations = []
    observations = []

    for accepted, edge in zip(members, edges):
        if not accepted:
            continue

        i, j, delta, shift, matches = edge
        weight = math.sqrt(min(matches, 15) / 10.0)
        equation = np.zeros(len(tiles))
        equation[i] = -weight
        equation[j] = weight
        equations.append(equation)
        observations.append((shift @ inverse - delta) * weight)

    corrections = np.linalg.lstsq(
        np.vstack([equations, 0.45 * np.eye(len(tiles))]),
        np.vstack([observations, np.zeros((len(tiles), 2))]),
        rcond=None,
    )[0]

    return matrix, centers + corrections, int(members.sum())


def _evaluate(tiles, fit, lower, upper):
    matrix, centers, registrations = fit
    inverse = np.linalg.inv(matrix)
    extent = upper - lower

    positions = [
        tile.xy @ inverse + center
        for tile, center in zip(tiles, centers)
    ]

    # Measure coverage and detection density over the requested region.
    gx = lower[0] + (np.arange(112) + 0.5) * extent[0] / 112
    gy = lower[1] + (np.arange(112) + 0.5) * extent[1] / 112
    xx, yy = np.meshgrid(gx, gy)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    coverage = np.zeros(len(grid), dtype=int)

    records = []
    observed = 0

    for index, (tile, center, points) in enumerate(
        zip(tiles, centers, positions)
    ):
        coverage += _visible(tile, (grid - center) @ matrix)

        inside = np.all((points >= lower) & (points < upper), axis=1)
        observed += int(inside.sum())

        for point, radius, strength in zip(
            points[inside], tile.radii[inside], tile.strengths[inside]
        ):
            records.append((
                float(point[0]), float(point[1]),
                float(radius), float(strength), index,
            ))

    coverage_fraction = float(np.mean(coverage > 0))
    density_count = observed / max(float(coverage.mean()), 1e-9)

    # Check re-detection independently of the translation-vote scores.
    trees = [
        cKDTree(points) if len(points) else None
        for points in positions
    ]

    possible = 0
    repeated = 0

    for i, j in combinations(range(len(tiles)), 2):
        if np.linalg.norm(centers[i] - centers[j]) > (
            0.95 * max(tiles[i].diameter_nm, tiles[j].diameter_nm)
        ):
            continue

        for source, destination in ((i, j), (j, i)):
            points = positions[source]
            if not len(points):
                continue

            visible = _visible(
                tiles[destination],
                (points - centers[destination]) @ matrix,
            )
            possible += int(visible.sum())

            if not visible.any() or trees[destination] is None:
                continue

            distances, nearest = trees[destination].query(points[visible])
            tolerance = np.maximum(
                15.0,
                0.6 * (
                    tiles[source].radii[visible]
                    + tiles[destination].radii[nearest]
                ),
            )

            repeated += len(np.unique(nearest[distances <= tolerance]))

    overlap_fraction = repeated / max(1, possible)

    count = 0

    if records:
        particles = np.asarray(records, dtype=float)
        particles = particles[np.argsort(-particles[:, 3])]
        tree = cKDTree(particles[:, :2])
        removed = np.zeros(len(particles), dtype=bool)
        largest_radius = float(particles[:, 2].max())

        for i, particle in enumerate(particles):
            if removed[i]:
                continue

            count += 1
            radius = particle[2]
            search_radius = max(15.0, 0.6 * (radius + largest_radius))
            neighbors = tree.query_ball_point(
                particle[:2], search_radius
            )

            # Each tile can contribute at most one observation to a
            # particle. Preserve closely spaced particles in one image.
            matches = {}

            for j in neighbors:
                if j <= i or removed[j] or particles[j, 4] == particle[4]:
                    continue

                distance = float(np.linalg.norm(
                    particle[:2] - particles[j, :2]
                ))
                tolerance = max(
                    15.0, 0.6 * (radius + particles[j, 2])
                )

                if distance <= tolerance:
                    tile_id = int(particles[j, 4])
                    if tile_id not in matches or distance < matches[tile_id][0]:
                        matches[tile_id] = (distance, j)

            for _, j in matches.values():
                removed[j] = True

    disagreement = abs(count - density_count) / max(1.0, density_count)

    reliable = (
        registrations >= max(2, len(tiles) // 3)
        and possible >= 8
        and overlap_fraction >= 0.60
        and disagreement <= 0.20
        and coverage_fraction >= 0.975
    )

    return {
        "count": int(count),
        "reliable": bool(reliable),
        "diagnostics": {
            "tiles": int(len(tiles)),
            "accepted_registrations": int(registrations),
            "pixel_size_nm": float(tiles[0].pixel_nm),
            "illuminated_diameter_nm": float(tiles[0].diameter_nm),
            "coverage_fraction": round(coverage_fraction, 4),
            "overlap_redetection": round(overlap_fraction, 4),
            "overlap_observations": int(possible),
            "density_count": round(float(density_count), 2),
            "density_disagreement": round(float(disagreement), 4),
            "stage_to_camera": matrix.tolist(),
        },
    }, grid[coverage == 0]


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

    best_result = None
    best_quality = -1.0
    best_density = None
    image_count = 0

    try:
        # The measured CETA field near 59 kx is approximately one micron.
        # Go directly to the working magnification instead of acquiring
        # a disposable image at another lens setting.
        selected = min(
            available,
            key=lambda value: abs(math.log(value.nominal / 59000.0)),
        )

        if not 50000.0 <= initial_mag.nominal <= 65000.0:
            magnification.value = selected

        # Use binned frames first. Escalate sampling and dose only when
        # the physical signal or registration checks require it.
        for attempt in range(2):
            size = 512 if attempt == 0 else 1024
            exposure = 0.065 if attempt == 0 else 0.16

            if attempt == 0:
                pilot_target = center.copy()
                focus_values = (0.0, -0.5e-6, -1.5e-6)
            else:
                pilot_target = center - 0.30 * extent
                focus_values = (-1.5e-6, -4.0e-6, -0.5e-6)

            def capture(actual_center):
                nonlocal exposure, image_count

                raw, pixel_nm, exposure = _acquire(
                    microscope, size, exposure
                )
                image_count += 1

                if raw is None:
                    return None

                return _detect_particles(
                    raw, pixel_nm, actual_center
                )

            actual = move_to(pilot_target)
            pilots = []

            for defocus in focus_values:
                focus.defocus = float(defocus)
                tile = capture(actual)

                if tile is None:
                    continue

                n = len(tile.xy)
                median_strength = (
                    float(np.median(tile.strengths)) if n else 0.0
                )

                score = (
                    n
                    * math.log1p(median_strength)
                    * math.sqrt(min(tile.excess, 12.0))
                )
                pilots.append((score, defocus, tile))

            if not pilots:
                # Increase magnification if the illuminated area was
                # too small to establish a usable analysis interior.
                if attempt == 0:
                    current = magnification.value
                    larger = min(
                        available,
                        key=lambda value: abs(
                            math.log(value.nominal / 80000.0)
                        ),
                    )
                    if larger.nominal > current.nominal:
                        magnification.value = larger
                continue

            score, chosen_focus, pilot = max(
                pilots, key=lambda item: item[0]
            )
            focus.defocus = float(chosen_focus)

            if len(pilot.xy):
                area = pilot.mask.sum() * pilot.pixel_nm ** 2
                estimate = len(pilot.xy) * float(np.prod(extent)) / area

                if best_density is None or score > best_density[0]:
                    best_density = (score, estimate, pilot.excess)

            # Particle-scale variance and independently detected peaks
            # must both support proceeding with a full raster.
            if len(pilot.xy) < 4 or pilot.excess < 1.12:
                continue

            if attempt == 0 and (
                pilot.diameter_nm < 700.0
                or pilot.pixel_nm > 3.0
            ):
                continue

            diameter = pilot.diameter_nm

            # A square cell's farthest corner lies at pitch / sqrt(2).
            # Use the measured interior diameter, not the whole detector.
            dimensions = np.maximum(
                1, np.ceil(extent / (0.69 * diameter)).astype(int)
            )
            nx, ny = map(int, dimensions)
            pitch = extent / dimensions

            xs = lower[0] + (np.arange(nx) + 0.5) * pitch[0]
            ys = lower[1] + (np.arange(ny) + 0.5) * pitch[1]

            targets = []

            for row in range(ny):
                columns = (
                    range(nx) if row % 2 == 0
                    else range(nx - 1, -1, -1)
                )
                for column in columns:
                    targets.append(np.array([xs[column], ys[row]]))

            tiles = [pilot]
            requested = [pilot_target.copy()]

            def add_tile(target):
                target = np.asarray(target, dtype=float)

                if any(
                    np.linalg.norm(target - previous) < 0.025 * diameter
                    for previous in requested
                ):
                    return

                actual_center = move_to(target)
                tile = capture(actual_center)

                if tile is not None:
                    tiles.append(tile)
                    requested.append(target.copy())

            # Measure both camera axes before the main sweep. Reuse
            # neighboring raster tiles whenever their positions coincide.
            for axis in range(2):
                step = float(np.clip(
                    pitch[axis], 0.28 * diameter, 0.69 * diameter
                ))
                direction = (
                    1.0 if pilot_target[axis] <= center[axis] else -1.0
                )
                target = pilot_target.copy()
                target[axis] += direction * step
                add_tile(target)

            fit = _fit_mosaic(tiles)

            if fit is None:
                # Shorter moves increase the common illuminated area.
                for axis in range(2):
                    target = pilot_target.copy()
                    target[axis] += 0.32 * diameter
                    add_tile(target)

                fit = _fit_mosaic(tiles)

            if fit is None:
                continue

            # The measured scale determines how much specimen area a
            # camera tile actually covers.
            matrix = fit[0]
            largest_gain = float(
                np.linalg.svd(matrix, compute_uv=False).max()
            )
            specimen_diameter = diameter / largest_gain

            adjusted = np.maximum(
                1,
                np.ceil(extent / (0.69 * specimen_diameter)).astype(int),
            )

            if np.any(adjusted > dimensions):
                nx, ny = map(int, adjusted)
                pitch = extent / adjusted
                xs = lower[0] + (np.arange(nx) + 0.5) * pitch[0]
                ys = lower[1] + (np.arange(ny) + 0.5) * pitch[1]

                targets = [
                    np.array([xs[column], ys[row]])
                    for row in range(ny)
                    for column in (
                        range(nx) if row % 2 == 0
                        else range(nx - 1, -1, -1)
                    )
                ]

            for target in targets:
                add_tile(target)

            fit = _fit_mosaic(tiles)

            if fit is None:
                continue

            result, uncovered = _evaluate(
                tiles, fit, lower, upper
            )

            # Correct measured coverage gaps rather than assuming that
            # the beam is centered or that its footprint is circular.
            for _ in range(3):
                if (
                    result["diagnostics"]["coverage_fraction"] >= 0.975
                    or not len(uncovered)
                ):
                    break

                gap_tree = cKDTree(uncovered)
                neighbors = gap_tree.query_ball_point(
                    uncovered,
                    0.28 * specimen_diameter,
                    return_length=True,
                )
                target = uncovered[int(np.argmax(neighbors))]
                previous_count = len(tiles)
                add_tile(target)

                if len(tiles) == previous_count:
                    break

                updated_fit = _fit_mosaic(tiles)
                if updated_fit is None:
                    break

                result, uncovered = _evaluate(
                    tiles, updated_fit, lower, upper
                )

            diagnostics = result["diagnostics"]
            diagnostics.update({
                "defocus_nm": round(float(chosen_focus * 1e9), 3),
                "exposure_s": round(float(exposure), 5),
                "pilot_detections": int(len(pilot.xy)),
                "pilot_band_variance_ratio": round(
                    float(pilot.excess), 3
                ),
                "image_size": int(size),
                "image_batches": int(image_count),
            })

            quality = (
                diagnostics["coverage_fraction"]
                * diagnostics["overlap_redetection"]
                / (1.0 + diagnostics["density_disagreement"])
            )

            if quality > best_quality:
                best_quality = quality
                best_result = result

            if result["reliable"]:
                return result

        if best_result is not None:
            best_result["diagnostics"]["reason"] = (
                "Overlap, coverage or density verification remained "
                "inconclusive after recalibration"
            )
            return best_result

        if best_density is not None:
            return {
                "count": int(round(best_density[1])),
                "reliable": False,
                "diagnostics": {
                    "reason": (
                        "No validated two-axis registration after shorter "
                        "stage steps and higher-resolution focus bracketing"
                    ),
                    "estimate_method": "illuminated pilot density",
                    "pilot_band_variance_ratio": round(
                        float(best_density[2]), 3
                    ),
                    "image_batches": int(image_count),
                },
            }

        return {
            "count": 0,
            "reliable": False,
            "diagnostics": {
                "reason": (
                    "No measurable particle signal after illumination, "
                    "exposure, focus and specimen-location adjustments"
                ),
                "image_batches": int(image_count),
            },
        }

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
