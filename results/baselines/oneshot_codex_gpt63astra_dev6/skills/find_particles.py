import math

import numpy as np
from scipy import ndimage as ndi
from scipy import fft
from scipy.spatial import cKDTree
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": (
        "Locate size- and aspect-selected particles using calibrated TEM "
        "image registration, segmentation and overlapping-field deduplication."
    ),
    "parameters": {},
}


def _acquire(microscope, size, exposure):
    image = microscope.acquisition.acquire_camera_image(
        CameraType.BM_CETA, int(size), float(exposure)
    )
    pixels = image.data.astype(np.float64)
    pixel_nm = float(image.metadata.binary_result.pixel_size.x) * 1e9
    return pixels.astype(np.float32), pixel_nm


def _signature(image):
    """Construct a background-suppressed Fourier registration image."""
    height, width = image.shape
    factor = max(1, min(height, width) // 1024)

    if factor > 1:
        h = height // factor
        w = width // factor
        reduced = image[:h * factor, :w * factor].reshape(
            h, factor, w, factor
        ).mean(axis=(1, 3))
    else:
        reduced = image.copy()

    fine = ndi.gaussian_filter(reduced, 0.75)
    fine -= ndi.gaussian_filter(reduced, 4.0)

    sample = fine[::3, ::3]
    scale = float(np.percentile(np.abs(sample), 99.8))
    if scale > 0:
        np.clip(fine, -2.5 * scale, 2.5 * scale, out=fine)

    for axis in range(2):
        n = fine.shape[axis]
        edge = max(2, n // 16)
        window = np.ones(n, dtype=np.float32)
        ramp = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        window[:edge] = ramp
        window[-edge:] = ramp[::-1]
        if axis == 0:
            fine *= window[:, None]
        else:
            fine *= window[None, :]

    return fft.rfft2(fine), fine.shape, factor


def _register(reference, moving, pixel_nm, expected=None, distance=None):
    """Return the moving field's center displacement in camera XY nanometres."""
    first, shape, factor = reference
    second = moving[0]

    spectrum = first * np.conj(second)
    magnitude = np.abs(spectrum)
    floor = max(float(magnitude.mean()) * 0.025, 1e-20)
    spectrum /= (magnitude + floor) ** 0.78

    correlation = fft.irfft2(spectrum, s=shape)
    h, w = shape
    unit = pixel_nm * factor

    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    xs[xs > w // 2] -= w
    ys[ys > h // 2] -= h

    if expected is not None:
        expected = np.asarray(expected, dtype=np.float64)
        xs += w * np.rint((expected[0] / unit - xs) / w)
        ys += h * np.rint((expected[1] / unit - ys) / h)
        radius = max(12.0, 0.13 * min(h, w))
        allowed = (
            (xs[None, :] - expected[0] / unit) ** 2
            + (ys[:, None] - expected[1] / unit) ** 2
        ) <= radius ** 2
    elif distance is not None:
        radius = distance / unit
        squared = xs[None, :] ** 2 + ys[:, None] ** 2
        allowed = (
            (squared >= (0.70 * radius) ** 2)
            & (squared <= (1.30 * radius) ** 2)
        )
    else:
        allowed = np.ones(shape, dtype=bool)

    if not np.any(allowed):
        return np.zeros(2, dtype=np.float64), 0.0

    valid = correlation[allowed]
    mean = float(valid.mean())
    deviation = float(valid.std())
    search = np.where(allowed, correlation, -np.inf)
    row, col = np.unravel_index(int(np.argmax(search)), shape)

    peak = float(correlation[row, col])
    quality = (peak - mean) / max(deviation, 1e-20)

    def interpolate(left, middle, right):
        denominator = left - 2.0 * middle + right
        if abs(denominator) < 1e-20:
            return 0.0
        return float(np.clip(
            0.5 * (left - right) / denominator, -0.75, 0.75
        ))

    dx = interpolate(
        float(correlation[row, (col - 1) % w]),
        peak,
        float(correlation[row, (col + 1) % w]),
    )
    dy = interpolate(
        float(correlation[(row - 1) % h, col]),
        peak,
        float(correlation[(row + 1) % h, col]),
    )

    displacement = np.array(
        [xs[col] + dx, ys[row] + dy], dtype=np.float64
    ) * unit

    return displacement, float(quality)


def _calibrate(microscope, move, initial, pixel_nm):
    """Measure both stage axes and their scale using four overlapping fields."""
    width_nm = min(initial.shape) * pixel_nm
    step = 0.285 * width_nm
    size = initial.shape[0]

    signatures = [_signature(initial)]

    for x, y in ((step, 0.0), (step, step), (0.0, step)):
        move(x, y)
        image, _ = _acquire(microscope, size, 0.065)
        signatures.append(_signature(image))
        del image

    measurements = []
    for i, j in ((0, 1), (3, 2), (1, 2), (0, 3)):
        vector, quality = _register(
            signatures[i], signatures[j], pixel_nm, distance=step
        )
        measurements.append((vector / step, quality))

    candidates = []
    for ix in (0, 1):
        for iy in (2, 3):
            x, qx = measurements[ix]
            y, qy = measurements[iy]
            nx = np.linalg.norm(x)
            ny = np.linalg.norm(y)
            if nx < 1e-8 or ny < 1e-8:
                continue

            orthogonality = abs(float(np.dot(x, y) / (nx * ny)))
            score = (
                math.log1p(max(qx, 0.0))
                + math.log1p(max(qy, 0.0))
                - 12.0 * orthogonality
                - 2.0 * (abs(nx - 1.0) + abs(ny - 1.0))
            )
            candidates.append((score, ix, iy))

    if not candidates:
        return None, None, 0.0, 1.0

    _, ix, iy = max(candidates)

    def combine(selected, alternatives):
        anchor = measurements[selected][0]
        vectors = []
        weights = []
        qualities = []

        for index in alternatives:
            vector, quality = measurements[index]
            if index == selected or np.linalg.norm(vector - anchor) < 0.065:
                vectors.append(vector)
                weights.append(max(1.0, min(quality, 60.0)))
                qualities.append(quality)

        return (
            np.average(np.asarray(vectors), axis=0, weights=weights),
            max(qualities),
        )

    x, qx = combine(ix, (0, 1))
    y, qy = combine(iy, (2, 3))

    sx = float(np.linalg.norm(x))
    sy = float(np.linalg.norm(y))
    unit_axes = np.column_stack((x / sx, y / sy))
    orthogonality = abs(float(np.dot(unit_axes[:, 0], unit_axes[:, 1])))

    u, _, vt = np.linalg.svd(unit_axes)
    rotation = u @ vt

    scales = np.array([sx, sy], dtype=np.float64)
    scales = np.where(
        (scales > 0.8) & (scales < 1.2), scales, 1.0
    )
    motion = rotation @ np.diag(scales)

    return rotation, motion, float(min(qx, qy)), orthogonality


def _background(image, diameter_px):
    """Estimate slowly varying illumination using robust spatial samples."""
    height, width = image.shape
    target = max(32.0, min(256.0, diameter_px * 2.0))
    block = 2 ** int(round(math.log2(target)))
    block = min(block, height // 4, width // 4)
    block = max(8, block)

    ny = height // block
    nx = width // block

    samples = image[:ny * block:2, :nx * block:2]
    samples = samples.reshape(ny, block // 2, nx, block // 2)
    coarse = np.median(samples, axis=(1, 3)).astype(np.float32)
    coarse = ndi.gaussian_filter(coarse, 0.85, mode="nearest")

    return ndi.zoom(
        coarse,
        (height / ny, width / nx),
        order=1,
        mode="nearest",
        grid_mode=True,
        prefilter=False,
    )[:height, :width]


def _shape(mask):
    """Measure centroid, equivalent diameter and principal-axis aspect."""
    rows, cols = np.nonzero(mask)
    area = len(rows)
    if area < 5:
        return None

    x = cols.astype(np.float64)
    y = rows.astype(np.float64)
    cx = float(x.mean())
    cy = float(y.mean())
    x -= cx
    y -= cy

    xx = float(np.dot(x, x) / area) + 1.0 / 12.0
    yy = float(np.dot(y, y) / area) + 1.0 / 12.0
    xy = float(np.dot(x, y) / area)

    difference = math.hypot(xx - yy, 2.0 * xy)
    major = 0.5 * (xx + yy + difference)
    minor = max(0.5 * (xx + yy - difference), 1e-8)
    aspect = math.sqrt(major / minor)
    diameter = 2.0 * math.sqrt(area / math.pi)
    fill = area / (4.0 * math.pi * math.sqrt(major * minor))

    return cx, cy, diameter, aspect, fill, area


def _separate(mask, measurement, minimum_area, maximum_area):
    """Split touching particles when their distance peaks are distinct."""
    _, _, _, _, fill, area = measurement

    if (
        area < max(30.0, 1.35 * minimum_area)
        or min(mask.shape) < 6
        or (fill >= 0.935 and area <= 1.15 * maximum_area)
    ):
        return [measurement]

    padded = np.pad(mask, 1, mode="constant")
    distance = ndi.distance_transform_edt(padded)
    distance = ndi.gaussian_filter(distance, 0.8)
    maximum = float(distance.max())

    if maximum < 2.5:
        return [measurement]

    peaks = h_maxima(distance, max(0.85, 0.16 * maximum))
    peaks &= padded
    markers, count = ndi.label(peaks)

    if count < 2:
        return [measurement]

    partition = watershed(-distance, markers, mask=padded)
    parts = []

    for index in range(1, count + 1):
        part = _shape(partition[1:-1, 1:-1] == index)
        if part is not None and part[5] >= max(5.0, minimum_area * 0.25):
            parts.append(part)

    if len(parts) < 2:
        return [measurement]

    if fill > 0.84 and area <= maximum_area:
        weighted_fill = sum(p[4] * p[5] for p in parts) / area
        if weighted_fill < fill + 0.025:
            return [measurement]

    return parts


def _detect(image, pixel_nm, size_range, aspect_range):
    """Segment locally calibrated particle silhouettes in one camera field."""
    lower, upper = size_range
    aspect_low, aspect_high = aspect_range
    height, width = image.shape

    min_diameter = max(1.0, lower / pixel_nm)
    max_diameter = max(min_diameter, upper / pixel_nm)
    minimum_area = math.pi * min_diameter ** 2 / 4.0
    maximum_area = math.pi * max_diameter ** 2 / 4.0

    representative = min(
        max_diameter,
        max(min_diameter * 1.8, 0.50 * max_diameter),
    )
    sigma = float(np.clip(min_diameter / 15.0, 0.65, 1.25))

    smooth = ndi.gaussian_filter(image, sigma, mode="nearest")
    background = _background(smooth, representative)
    smooth -= background
    del background

    sample = smooth[::2, ::2]
    center = float(np.median(sample))
    smooth -= center

    sample = smooth[::2, ::2]
    noise = 1.4826 * float(np.median(np.abs(sample)))
    low_tail, high_tail = np.percentile(sample, [0.02, 99.98])
    dark = max(0.0, -float(low_tail))
    bright = max(0.0, float(high_tail))
    contrast = max(dark, bright)

    if contrast <= 1e-10:
        return []

    noise = max(noise, contrast * 1e-5)

    if dark >= bright * 1.25:
        polarities = [(-1.0, dark)]
    elif bright >= dark * 1.25:
        polarities = [(1.0, bright)]
    else:
        polarities = [(-1.0, dark), (1.0, bright)]

    detections = []

    for polarity, tail in polarities:
        if tail < 3.4 * noise:
            continue

        signal = smooth * polarity
        threshold = max(3.15 * noise, 0.17 * tail)
        foreground = signal > threshold

        labels, _ = ndi.label(
            foreground, structure=np.ones((3, 3), dtype=np.uint8)
        )
        del foreground

        objects = ndi.find_objects(labels)

        for index, bounds in enumerate(objects, start=1):
            if bounds is None:
                continue

            ys, xs = bounds
            bh = ys.stop - ys.start
            bw = xs.stop - xs.start

            if (
                bh * bw < max(5.0, 0.32 * minimum_area)
                or min(bh, bw) < 2
                or bh * bw > max(64.0 * maximum_area, 20000.0)
            ):
                continue

            if (
                ys.start <= 1 or xs.start <= 1
                or ys.stop >= height - 1 or xs.stop >= width - 1
            ):
                continue

            pad = max(4, int(math.ceil(0.30 * max(bh, bw))))
            y0 = max(0, ys.start - pad)
            y1 = min(height, ys.stop + pad)
            x0 = max(0, xs.start - pad)
            x1 = min(width, xs.stop + pad)

            patch = signal[y0:y1, x0:x1]
            local_labels = labels[y0:y1, x0:x1]
            seed = local_labels == index
            seed_area = int(seed.sum())

            if seed_area < max(5.0, 0.30 * minimum_area):
                continue

            exterior = patch[local_labels == 0]
            if exterior.size < 5:
                continue

            baseline = float(np.median(exterior))
            interior = float(np.percentile(patch[seed], 65.0))
            amplitude = interior - baseline

            if amplitude < 3.6 * noise:
                continue

            level = baseline + max(0.48 * amplitude, 2.1 * noise)
            refined = (patch >= level) & (
                seed | (local_labels == 0)
            )

            local_components, count = ndi.label(
                refined, structure=np.ones((3, 3), dtype=np.uint8)
            )
            if count == 0:
                continue

            overlap = np.bincount(
                local_components[seed].ravel(), minlength=count + 1
            )
            overlap[0] = 0

            if overlap.max() == 0:
                continue

            component = local_components == int(np.argmax(overlap))
            component = ndi.binary_fill_holes(component)
            measurement = _shape(component)

            if measurement is None:
                continue

            parts = _separate(
                component, measurement, minimum_area, maximum_area
            )

            for cx, cy, diameter, aspect, fill, area in parts:
                diameter_nm = diameter * pixel_nm

                if not (lower <= diameter_nm <= upper):
                    continue

                if aspect_high <= 1.0:
                    reported_aspect = 1.0 / aspect
                else:
                    reported_aspect = aspect

                if not (aspect_low <= reported_aspect <= aspect_high):
                    continue

                if fill < 0.63 or area < 6:
                    continue

                x = x0 + cx
                y = y0 + cy
                clearance = min(x, y, width - 1 - x, height - 1 - y)

                if clearance < 0.45 * diameter:
                    continue

                offset = np.array(
                    [
                        (x - (width - 1) / 2.0) * pixel_nm,
                        (y - (height - 1) / 2.0) * pixel_nm,
                    ],
                    dtype=np.float64,
                )

                confidence = (
                    min(1.0, clearance / max(10.0, 1.5 * diameter))
                    * min(1.0, fill)
                    * min(1.0, amplitude / (8.0 * noise))
                )

                detections.append(
                    (offset, float(diameter_nm), float(confidence))
                )

        del signal, labels, objects

    return detections


def _deduplicate(candidates, pixel_nm):
    if not candidates:
        return []

    coordinates = np.asarray([item[0] for item in candidates])
    diameters = np.asarray([item[1] for item in candidates])
    quality = np.asarray([item[2] for item in candidates])

    tree = cKDTree(coordinates)
    suppressed = np.zeros(len(candidates), dtype=bool)
    retained = []

    for index in np.argsort(-quality, kind="stable"):
        if suppressed[index]:
            continue

        retained.append(coordinates[index])
        radius = max(2.0 * pixel_nm, 0.38 * diameters[index] + 3.0)

        for other in tree.query_ball_point(coordinates[index], radius):
            if other == index or suppressed[other]:
                continue

            separation = float(np.linalg.norm(
                coordinates[index] - coordinates[other]
            ))
            tolerance = max(
                1.8 * pixel_nm,
                0.34 * min(diameters[index], diameters[other]) + 3.0,
            )
            if separation <= tolerance:
                suppressed[other] = True

    return retained


def run(microscope, **params) -> dict:
    size_range = tuple(float(v) for v in params["size_nm"])
    aspect_range = tuple(float(v) for v in params["aspect"])

    lower, upper = size_range
    aspect_low, aspect_high = aspect_range

    if (
        lower < 0.0 or upper <= 0.0 or lower > upper
        or aspect_low < 0.0 or aspect_high <= 0.0
        or aspect_low > aspect_high
    ):
        raise ValueError("Invalid particle size or aspect interval")

    stage = microscope.specimen.stage
    initial_position = stage.position
    initial_x = float(initial_position.x)
    initial_y = float(initial_position.y)
    initial_nm = np.array([initial_x, initial_y]) * 1e9

    magnification = microscope.optics.magnification
    original_mag = magnification.value
    focus = microscope.optics.focusing.tem
    original_defocus = float(focus.defocus)

    magnifications = [
        value for value in magnification.available_values
        if float(value.nominal) > 0.0
    ]

    def choose_magnification(target):
        return min(
            magnifications,
            key=lambda value: abs(math.log(float(value.nominal) / target)),
        )

    def move(dx_nm, dy_nm):
        stage.absolute_move(StagePosition(
            x=initial_x + float(dx_nm) * 1e-9,
            y=initial_y + float(dy_nm) * 1e-9,
            a=0.0,
        ))

    reliable = True
    candidates = []
    registration_failures = 0
    fields = 0

    try:
        if abs(float(initial_position.a or 0.0)) > 1e-9:
            stage.absolute_move(StagePosition(a=0.0))

        focus.defocus = 0.0

        characteristic = max(lower, min(0.45 * upper, 26.0), 5.0)
        frame_size = 4096 if characteristic < 55.0 else 2048

        elongation = (
            aspect_high if aspect_high >= 1.0
            else 1.0 / max(aspect_low, 0.05)
        )
        margin = min(
            650.0, max(35.0, 0.65 * upper * math.sqrt(elongation))
        )

        full_field = 6000.0 * math.sqrt(2.0) + 2.0 * margin
        desired_field = min(
            full_field,
            max(3200.0, frame_size * characteristic / 13.0),
        )

        pilot_mag = choose_magnification(6500.0)
        magnification.value = pilot_mag
        pilot, pilot_pixel = _acquire(microscope, 1024, 0.035)
        pilot_width = pilot.shape[1] * pilot_pixel
        del pilot

        target_mag = (
            float(pilot_mag.nominal) * pilot_width / desired_field
        )
        selected = choose_magnification(target_mag)
        magnification.value = selected

        base, pixel_nm = _acquire(microscope, frame_size, 0.12)
        field_width = min(base.shape) * pixel_nm

        corrected_mag = choose_magnification(
            float(selected.nominal) * field_width / desired_field
        )
        if (
            abs(math.log(field_width / desired_field)) > 0.13
            and float(corrected_mag.nominal) != float(selected.nominal)
        ):
            del base
            selected = corrected_mag
            magnification.value = selected
            base, pixel_nm = _acquire(microscope, frame_size, 0.12)
            field_width = min(base.shape) * pixel_nm

        if frame_size > 2048:
            calibration_image, calibration_pixel = _acquire(
                microscope, 2048, 0.065
            )
            if min(calibration_image.shape) * calibration_pixel < 1900.0:
                del calibration_image
                calibration_image = base
                calibration_pixel = pixel_nm
        else:
            calibration_image = base
            calibration_pixel = pixel_nm

        rotation, motion, calibration_quality, axis_error = _calibrate(
            microscope, move, calibration_image, calibration_pixel
        )
        del calibration_image

        if rotation is None:
            return {
                "positions_nm": [],
                "reliable": False,
                "diagnostics": {
                    "reason": "Unable to measure camera-to-stage orientation"
                },
            }

        if calibration_quality < 7.0 or axis_error > 0.045:
            reliable = False

        if lower > 0.0 and lower / pixel_nm < 5.0:
            reliable = False

        camera_extent = 3000.0 * np.sum(np.abs(rotation), axis=1)
        usable_half = field_width / 2.0 - min(
            margin, field_width * 0.18
        )
        remaining = np.maximum(camera_extent - usable_half, 0.0)

        counts = np.ceil(
            remaining / (0.60 * field_width)
        ).astype(int)

        spacing = np.zeros(2, dtype=np.float64)
        for axis in range(2):
            if counts[axis] > 0:
                spacing[axis] = max(
                    0.26 * field_width,
                    remaining[axis] / counts[axis],
                )

        planned = []
        stage_half_extent = usable_half * np.sum(
            np.abs(rotation), axis=0
        )

        for iy in range(-int(counts[1]), int(counts[1]) + 1):
            for ix in range(-int(counts[0]), int(counts[0]) + 1):
                center = np.array([ix, iy], dtype=np.float64) * spacing
                stage_center = rotation.T @ center
                if np.any(
                    np.abs(stage_center) > 3000.0 + stage_half_extent
                ):
                    continue
                planned.append((ix, iy))

        planned.sort(key=lambda key: (
            abs(key[0]) + abs(key[1]),
            key[1],
            key[0],
        ))

        known = {}

        for ix, iy in planned:
            key = (ix, iy)
            nominal_center = np.array(
                [ix, iy], dtype=np.float64
            ) * spacing

            if key == (0, 0):
                image = base
                actual_center = np.zeros(2, dtype=np.float64)
                signature = _signature(image) if len(planned) > 1 else None
                field_confidence = 1.0
            else:
                command = np.linalg.solve(motion, nominal_center)
                move(command[0], command[1])

                image, current_pixel = _acquire(
                    microscope, frame_size, 0.12
                )
                signature = _signature(image)
                estimates = []

                neighbors = sorted(
                    known,
                    key=lambda neighbor: np.linalg.norm(
                        nominal_center - known[neighbor][0]
                    ),
                )

                for neighbor in neighbors[:4]:
                    previous_nominal, previous_center, previous_signature = (
                        known[neighbor]
                    )
                    expected = nominal_center - previous_nominal

                    if np.max(np.abs(expected)) > 0.78 * field_width:
                        continue

                    offset, quality = _register(
                        previous_signature,
                        signature,
                        current_pixel,
                        expected=expected,
                    )

                    if quality >= 6.5:
                        estimates.append((
                            previous_center + offset,
                            float(quality),
                        ))

                    if quality >= 18.0 and len(estimates) >= 2:
                        break

                if estimates:
                    estimates.sort(key=lambda item: -item[1])
                    anchor = estimates[0][0]
                    consistent = [
                        item for item in estimates
                        if np.linalg.norm(item[0] - anchor)
                        <= max(6.0 * pixel_nm, 0.012 * field_width)
                    ]
                    actual_center = np.average(
                        np.asarray([item[0] for item in consistent]),
                        axis=0,
                        weights=[
                            min(item[1], 60.0) for item in consistent
                        ],
                    )
                    field_confidence = min(
                        1.0, estimates[0][1] / 12.0
                    )
                else:
                    actual_center = nominal_center
                    field_confidence = 0.55
                    registration_failures += 1
                    reliable = False

            known[key] = (nominal_center, actual_center, signature)
            fields += 1

            detections = _detect(
                image, pixel_nm, size_range, aspect_range
            )

            for offset, diameter, confidence in detections:
                relative_stage = rotation.T @ (actual_center + offset)

                if np.any(np.abs(relative_stage) > 3000.0):
                    continue

                candidates.append((
                    relative_stage,
                    diameter,
                    confidence * field_confidence,
                ))

            if key == (0, 0):
                del base
            del image

        unique = _deduplicate(candidates, pixel_nm)
        absolute = [
            [
                float(initial_nm[0] + position[0]),
                float(initial_nm[1] + position[1]),
            ]
            for position in unique
        ]
        absolute.sort(key=lambda point: (point[0], point[1]))

        result = {"positions_nm": absolute}

        if not reliable:
            result["reliable"] = False
            result["diagnostics"] = {
                "pixel_size_nm": float(pixel_nm),
                "fields": int(fields),
                "calibration_peak_score": float(calibration_quality),
                "axis_orthogonality_error": float(axis_error),
                "unregistered_fields": int(registration_failures),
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
                magnification.value = original_mag
            finally:
                focus.defocus = original_defocus
