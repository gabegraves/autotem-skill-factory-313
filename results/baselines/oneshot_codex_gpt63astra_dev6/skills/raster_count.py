import math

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
        "Count particles in a rectangular specimen region using overlapping "
        "bright-field TEM images, measured image registration, multiscale "
        "particle detection and spatial deduplication."
    ),
    "parameters": {},
}


def _acquire(microscope, exposure):
    image = microscope.acquisition.acquire_camera_image(
        CameraType.BM_CETA, 1024, float(exposure)
    )
    data = image.data.astype(np.float64)
    pixel_nm = float(image.metadata.binary_result.pixel_size.x) * 1e9

    if not np.isfinite(data).all():
        finite = data[np.isfinite(data)]
        data[~np.isfinite(data)] = np.median(finite) if finite.size else 0.0

    if data.min() >= 0.0:
        data = np.sqrt(data + 0.375)

    data -= np.median(data)
    return data.astype(np.float32), pixel_nm


def _spectrum(image):
    height, width = image.shape
    factor = max(1, min(height, width) // 512)

    if factor > 1:
        h = height // factor
        w = width // factor
        image = image[:h * factor, :w * factor].reshape(
            h, factor, w, factor
        ).mean(axis=(1, 3))

    detail = (
        ndimage.gaussian_filter(image, 0.9)
        - ndimage.gaussian_filter(image, 5.0)
    )

    limit = float(np.percentile(np.abs(detail), 99.5))
    if limit > 0:
        np.clip(detail, -limit, limit, out=detail)

    h, w = detail.shape
    wy = np.minimum(1.0, np.minimum(np.arange(h), np.arange(h)[::-1])
                    / max(1.0, 0.06 * h))
    wx = np.minimum(1.0, np.minimum(np.arange(w), np.arange(w)[::-1])
                    / max(1.0, 0.06 * w))
    detail *= wy[:, None] * wx[None, :]

    spectrum = fft.rfft2(detail, s=(2 * h, 2 * w))
    amplitude = np.abs(spectrum)
    spectrum /= np.sqrt(amplitude + 0.2 * amplitude.mean() + 1e-12)

    return spectrum, factor, h, w


def _register(first, second, pixel_nm, distance_nm):
    spectrum_a, factor, h, w = first
    spectrum_b = second[0]

    correlation = fft.fftshift(
        fft.irfft2(spectrum_a * np.conj(spectrum_b), s=(2 * h, 2 * w))
    )

    scale = pixel_nm * factor
    expected = distance_nm / scale

    yy = np.arange(-h, h, dtype=np.float32)[:, None]
    xx = np.arange(-w, w, dtype=np.float32)[None, :]
    radius_squared = xx * xx + yy * yy

    tolerance = max(0.27 * expected, 8.0)
    mask = (
        (radius_squared >= max(2.0, expected - tolerance) ** 2)
        & (radius_squared <= (expected + tolerance) ** 2)
    )

    values = correlation[mask]
    if values.size == 0:
        return np.zeros(2), 0.0

    background = float(np.median(values))
    spread = float(np.std(values))
    if spread < 1e-12:
        return np.zeros(2), 0.0

    correlation[~mask] = -np.inf
    y, x = np.unravel_index(np.argmax(correlation), correlation.shape)
    peak = float(correlation[y, x])
    quality = (peak - background) / spread

    def refine(left, middle, right):
        denominator = left - 2.0 * middle + right
        if not np.isfinite(denominator) or denominator >= -1e-12:
            return 0.0
        return float(np.clip(
            0.5 * (left - right) / denominator, -0.5, 0.5
        ))

    dx = dy = 0.0
    if 0 < x < 2 * w - 1 and 0 < y < 2 * h - 1:
        dx = refine(correlation[y, x - 1], peak, correlation[y, x + 1])
        dy = refine(correlation[y - 1, x], peak, correlation[y + 1, x])

    shift = np.array([x - w + dx, y - h + dy]) * scale
    return shift, float(quality)


def _detect_particles(image, pixel_nm):
    low, high = np.percentile(image, [0.5, 99.5])
    span = float(high - low)

    if span <= 1e-10:
        return np.empty((0, 4), dtype=float)

    sigma = 0.95
    fine = ndimage.gaussian_filter(image, sigma)
    middle = ndimage.gaussian_filter(fine, sigma)

    residual = image - fine
    noise = float(
        np.median(np.abs(residual - np.median(residual))) / 0.58
    )

    angles = np.arange(24) * (2.0 * np.pi / 24.0)
    cosines = np.cos(angles)
    sines = np.sin(angles)

    candidates = []
    stride = 1
    max_radius = min(
        0.115 * min(image.shape),
        135.0 / pixel_nm
    )

    while min(fine.shape) >= 24 and 1.92 * sigma * stride <= max_radius:
        coarse = ndimage.gaussian_filter(middle, sigma * math.sqrt(2.0))
        coarser = ndimage.gaussian_filter(coarse, 2.0 * sigma)

        for inner, outer, blur in (
            (fine, coarse, sigma),
            (middle, coarser, sigma * math.sqrt(2.0)),
        ):
            radius = 1.92 * blur
            physical_radius = radius * stride

            if physical_radius > max_radius:
                continue

            response = outer - inner

            sample = response[::2, ::2]
            median = float(np.median(sample))
            band_noise = float(
                np.median(np.abs(sample - median)) / 0.67449
            )

            threshold = max(
                0.008 * span,
                5.6 * 0.189 * noise / (blur * stride),
                min(4.5 * band_noise, 0.15 * span),
            )

            maxima = ndimage.maximum_filter(
                response, size=5, mode="nearest"
            )

            ys, xs = np.nonzero(
                (response >= threshold) & (response == maxima)
            )

            if not len(xs):
                continue

            margin = int(math.ceil(2.8 * radius))
            valid = (
                (xs >= margin)
                & (ys >= margin)
                & (xs < inner.shape[1] - margin)
                & (ys < inner.shape[0] - margin)
            )
            xs = xs[valid]
            ys = ys[valid]

            if not len(xs):
                continue

            strengths = response[ys, xs]
            centers = inner[ys, xs]

            # A particle has a brighter surrounding annulus. A carbon
            # support step usually has a dark half-plane beside it.
            ring_x = xs[:, None] + 1.95 * radius * cosines[None, :]
            ring_y = ys[:, None] + 1.95 * radius * sines[None, :]
            ring = ndimage.map_coordinates(
                inner, [ring_y, ring_x], order=1, mode="nearest"
            )

            bright = ring > (
                centers[:, None] + 0.72 * strengths[:, None]
            )

            valid = (
                (bright.sum(axis=1) >= 16)
                & (np.median(ring, axis=1) > centers + strengths)
            )

            for x, y, strength, center in zip(
                xs[valid], ys[valid], strengths[valid], centers[valid]
            ):
                patch = inner[
                    y - margin:y + margin + 1,
                    x - margin:x + margin + 1,
                ]

                mask = patch < center + 0.78 * strength
                labels, _ = ndimage.label(
                    mask, structure=np.ones((3, 3), dtype=np.uint8)
                )
                label = labels[margin, margin]

                if label == 0:
                    continue

                component = labels == label

                if (
                    component[0].any()
                    or component[-1].any()
                    or component[:, 0].any()
                    or component[:, -1].any()
                ):
                    continue

                cy, cx = np.nonzero(component)
                area = len(cx)
                expected_area = math.pi * radius * radius

                if area < max(4, 0.24 * expected_area):
                    continue
                if area > 2.8 * expected_area:
                    continue

                mx = float(cx.mean())
                my = float(cy.mean())

                if math.hypot(mx - margin, my - margin) > 0.9 * radius:
                    continue

                ux = cx - mx
                uy = cy - my
                moment_x = float(np.mean(ux * ux)) + 0.0833
                moment_y = float(np.mean(uy * uy)) + 0.0833
                moment_xy = float(np.mean(ux * uy))

                trace = moment_x + moment_y
                difference = math.hypot(
                    moment_x - moment_y, 2.0 * moment_xy
                )
                aspect = math.sqrt(
                    (trace + difference)
                    / max(trace - difference, 1e-8)
                )

                if aspect > 5.0:
                    continue

                equivalent_radius = math.sqrt(area / math.pi) * stride

                candidates.append((
                    float(strength),
                    (float(x) + mx - margin) * stride,
                    (float(y) + my - margin) * stride,
                    equivalent_radius,
                ))

        fine = coarse[::2, ::2]
        middle = coarser[::2, ::2]
        stride *= 2

    if not candidates:
        return np.empty((0, 4), dtype=float)

    candidates = np.asarray(candidates, dtype=float)
    candidates = candidates[np.argsort(-candidates[:, 0])]

    # Suppress repeated detections of the same particle at adjacent scales.
    tree = cKDTree(candidates[:, 1:3])
    selected = np.zeros(len(candidates), dtype=bool)
    suppressed = np.zeros(len(candidates), dtype=bool)

    for i, candidate in enumerate(candidates):
        if suppressed[i]:
            continue

        nearby = tree.query_ball_point(
            candidate[1:3], max(2.0, 1.15 * candidate[3])
        )

        if selected[nearby].any():
            continue

        selected[i] = True
        suppressed[nearby] = True

    return candidates[selected]


def _fit_mosaic(stage_centers, edges, field_nm):
    count = len(stage_centers)
    basis = np.eye(2)
    supported = [False, False]

    # Estimate each stage axis independently so that camera reflections
    # and arbitrary image rotations are both permitted.
    for axis in range(2):
        vectors = []
        weights = []

        for i, j, shift, quality in edges:
            delta = stage_centers[j] - stage_centers[i]
            if abs(delta[axis]) < 1e-6 or quality < 5.0:
                continue

            vector = shift / delta[axis]
            length = np.linalg.norm(vector)

            if 0.72 <= length <= 1.28:
                vectors.append(vector)
                weights.append(min(20.0, quality - 4.0))

        if not vectors:
            continue

        vectors = np.asarray(vectors)
        weights = np.asarray(weights)

        distances = np.linalg.norm(
            vectors[:, None, :] - vectors[None, :, :], axis=2
        )
        consensus = (distances < 0.115) @ weights
        best = int(np.argmax(consensus))
        members = distances[best] < 0.115

        basis[:, axis] = np.average(
            vectors[members], axis=0, weights=weights[members]
        )
        supported[axis] = bool(
            members.sum() >= 2 or weights[best] >= 7.0
        )

    if supported[0] and not supported[1]:
        basis[:, 1] = [-basis[1, 0], basis[0, 0]]
    elif supported[1] and not supported[0]:
        basis[:, 0] = [basis[1, 1], -basis[0, 1]]

    u, _, vt = np.linalg.svd(basis)
    rotation = u @ vt

    origin = stage_centers.mean(axis=0)
    predicted = (stage_centers - origin) @ rotation.T

    equations = []
    observations = []

    for i, j, shift, quality in edges:
        if quality < 5.0:
            continue

        expected = predicted[j] - predicted[i]
        error = shift - expected

        if np.linalg.norm(error) > 0.115 * field_nm:
            continue

        weight = math.sqrt(min(1.0, (quality - 4.0) / 7.0))
        equation = np.zeros(count)
        equation[i] = -weight
        equation[j] = weight

        equations.append(equation)
        observations.append(error * weight)

    if equations:
        matrix = np.vstack([np.asarray(equations), 0.16 * np.eye(count)])
        target = np.vstack([
            np.asarray(observations),
            np.zeros((count, 2)),
        ])

        correction = np.linalg.lstsq(matrix, target, rcond=None)[0]
        predicted += correction

    corrected_centers = predicted @ rotation + origin
    reliable = all(supported) and len(equations) >= max(1, count // 3)

    return rotation, corrected_centers, reliable, len(equations)


def run(microscope, **params) -> dict:
    region = np.asarray(params["region_nm"], dtype=float)

    if region.shape != (4,) or not np.isfinite(region).all():
        raise ValueError("region_nm must contain four finite coordinates")

    lower = np.minimum(region[:2], region[2:])
    upper = np.maximum(region[:2], region[2:])
    extent = upper - lower

    if np.any(extent <= 0):
        return {"count": 0}

    stage = microscope.specimen.stage
    optics = microscope.optics
    focus = optics.focusing.tem
    magnification = optics.magnification

    initial_position = stage.position
    initial_x = float(initial_position.x)
    initial_y = float(initial_position.y)
    initial_mag = magnification.value
    initial_focus = float(focus.defocus)

    magnifications = [
        value for value in magnification.available_values
        if value.nominal > 0
    ]

    def set_magnification(target):
        value = min(
            magnifications,
            key=lambda item: abs(math.log(item.nominal / target)),
        )
        magnification.value = value
        return value

    def move_to(position_nm):
        stage.absolute_move(StagePosition(
            x=float(position_nm[0]) * 1e-9,
            y=float(position_nm[1]) * 1e-9,
            a=0.0,
        ))

    try:
        center = 0.5 * (lower + upper)
        move_to(center)

        current_mag = set_magnification(50000.0)
        focus.defocus = 0.0

        # Measure the actual field of view, including camera binning.
        probe, probe_pixel_nm = _acquire(microscope, 0.06)
        probe_field = min(probe.shape) * probe_pixel_nm

        target_field = float(np.clip(
            max(extent) / 2.0, 750.0, 1150.0
        ))

        target_mag = current_mag.nominal * probe_field / target_field
        selected_mag = set_magnification(target_mag)
        focus.defocus = 0.0

        if selected_mag.nominal != current_mag.nominal:
            probe, probe_pixel_nm = _acquire(microscope, 0.06)

        field_nm = min(probe.shape) * probe_pixel_nm

        # A pitch below 0.55 field widths leaves overlap even for
        # a 45-degree rotation between stage and camera coordinates.
        nx = max(2, int(math.ceil(extent[0] / (0.545 * field_nm))))
        ny = max(2, int(math.ceil(extent[1] / (0.545 * field_nm))))

        pitch = extent / np.array([nx, ny], dtype=float)
        xs = lower[0] + (np.arange(nx) + 0.5) * pitch[0]
        ys = lower[1] + (np.arange(ny) + 0.5) * pitch[1]

        stage_centers = np.array(
            [[x, y] for y in ys for x in xs], dtype=float
        )

        detections = [None] * (nx * ny)
        edges = []
        previous_row = {}

        for row in range(ny):
            current_row = {}
            columns = range(nx) if row % 2 == 0 else range(nx - 1, -1, -1)
            previous_column = None

            for column in columns:
                index = row * nx + column
                move_to(stage_centers[index])

                image, pixel_nm = _acquire(microscope, 0.4)
                height, width = image.shape

                spectrum = _spectrum(image)
                current_row[column] = spectrum

                if previous_column is not None:
                    other = row * nx + previous_column
                    shift, quality = _register(
                        current_row[previous_column],
                        spectrum,
                        pixel_nm,
                        pitch[0],
                    )
                    edges.append((other, index, shift, quality))

                if row > 0:
                    other = (row - 1) * nx + column
                    shift, quality = _register(
                        previous_row[column],
                        spectrum,
                        pixel_nm,
                        pitch[1],
                    )
                    edges.append((other, index, shift, quality))

                previous_column = column

                particles = _detect_particles(image, pixel_nm)

                if len(particles):
                    offsets = (
                        particles[:, 1:3]
                        - np.array([(width - 1) / 2, (height - 1) / 2])
                    ) * pixel_nm

                    radii = particles[:, 3] * pixel_nm
                    detections[index] = (
                        offsets,
                        radii,
                        particles[:, 0],
                    )

            previous_row = current_row

        rotation, centers, reliable, registrations = _fit_mosaic(
            stage_centers, edges, field_nm
        )

        # Give each location to its nearest registered tile center.
        # This creates non-overlapping ownership regions without
        # introducing image blending artifacts at tile boundaries.
        center_tree = cKDTree(centers)
        owned = []

        for index, detection in enumerate(detections):
            if detection is None:
                continue

            offsets, radii, strengths = detection
            positions = offsets @ rotation + centers[index]

            inside = np.all(
                (positions >= lower) & (positions < upper), axis=1
            )

            _, owners = center_tree.query(positions)
            keep = inside & (owners == index)

            for position, radius, strength in zip(
                positions[keep], radii[keep], strengths[keep]
            ):
                owned.append((
                    float(position[0]),
                    float(position[1]),
                    float(radius),
                    float(strength),
                    index,
                ))

        count = 0

        if owned:
            particles = np.asarray(owned, dtype=float)
            particles = particles[np.argsort(-particles[:, 3])]
            tree = cKDTree(particles[:, :2])
            removed = np.zeros(len(particles), dtype=bool)

            # Resolve residual duplicates caused by registration
            # uncertainty on opposite sides of an ownership boundary.
            for i, particle in enumerate(particles):
                if removed[i]:
                    continue

                count += 1
                radius = particle[2]
                search_radius = max(3.5 * probe_pixel_nm, 1.5 * radius)

                for j in tree.query_ball_point(
                    particle[:2], search_radius
                ):
                    if j <= i or removed[j]:
                        continue
                    if particles[j, 4] == particle[4]:
                        continue

                    other_radius = particles[j, 2]
                    separation = np.linalg.norm(
                        particle[:2] - particles[j, :2]
                    )
                    tolerance = max(
                        2.5 * probe_pixel_nm,
                        0.55 * (radius + other_radius),
                    )

                    if separation < tolerance:
                        removed[j] = True

        result = {"count": int(count)}

        if not reliable:
            result["reliable"] = False
            result["diagnostics"] = {
                "tiles": int(nx * ny),
                "accepted_registrations": int(registrations),
                "pixel_size_nm": float(probe_pixel_nm),
                "reason": "Limited overlapping image registration evidence",
            }

        return result

    finally:
        try:
            stage.absolute_move(StagePosition(
                x=initial_x,
                y=initial_y,
                a=0.0,
            ))
        finally:
            try:
                magnification.value = initial_mag
            finally:
                focus.defocus = initial_focus
