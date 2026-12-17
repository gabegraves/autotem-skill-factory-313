"""Illumination-controlled TEM particle search.

The camera field is calibrated from image metadata and measured stage
displacements. Only illuminated detector interiors enter registration
and particle measurements.

Verified with synthetic rotated particle fields, clipped illumination,
blank frames and parallel-axis registration failures. Performance on
the six supplied experimental cases remains unverified.
"""

import math
import time
from contextlib import ExitStack

import numpy as np
from scipy import fft, ndimage as ndi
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
        "Locate size- and aspect-selected particles using controlled "
        "illumination, empirical stage calibration, overlapping TEM "
        "fields and spatial deduplication."
    ),
    "parameters": {},
}


class _Incomplete(Exception):
    """A physical measurement or coverage requirement was not satisfied."""


def _reduce(image, n):
    """Reduce square detector frames by area averaging."""
    k = image.shape[0] // n
    if k <= 1:
        return image
    return image.reshape(n, k, n, k).mean(axis=(1, 3))


def _illumination(image):
    """Measure beam coverage independently of particle contrast."""
    small = _reduce(image, 256)
    profile = ndi.gaussian_filter(small, 1.2)
    level = float(np.percentile(profile, 99))

    lit = profile > max(2.0, 0.5 * level)
    center = float(np.median(profile[96:160, 96:160]))
    corners = min(
        float(np.median(patch))
        for patch in (
            profile[:18, :18],
            profile[-18:, :18],
            profile[:18, -18:],
            profile[-18:, -18:],
        )
    )

    # Preserve strongly absorbing particles enclosed by the beam.
    envelope = ndi.binary_fill_holes(lit)
    fraction = float(envelope.mean())
    ratio = corners / max(center, 1.0)

    full = (
        fraction > 0.95
        and ratio > 0.70
        and center > 0.5 * level
    )

    # Eight pixels at 256 samples exclude approximately 3% of the field.
    safe = ndi.minimum_filter(
        envelope,
        size=17,
        mode="constant",
        cval=0,
    )

    return full, safe, fraction, ratio, level


def _signature(image, safe):
    """Suppress illumination gradients and taper the valid interior."""
    a = _reduce(image, 1024)
    k = a.shape[0] // safe.shape[0]
    mask = safe.repeat(k, axis=0).repeat(k, axis=1)

    if not mask.any():
        raise _Incomplete("No illuminated registration interior")

    a = np.where(mask, a, np.median(a[mask]))
    detail = (
        ndi.gaussian_filter(a, 0.65)
        - ndi.gaussian_filter(a, 5.0)
    )

    scale = float(np.percentile(np.abs(detail[mask]), 99.8))
    detail = np.clip(detail, -2.0 * scale, 2.0 * scale)

    distance = ndi.distance_transform_cdt(
        mask, metric="chessboard"
    )
    taper = np.sin(
        np.minimum(distance / 32.0, 1.0) * (np.pi / 2.0)
    ) ** 2

    detail *= taper
    return fft.rfft2(detail)


def _register(first, second, width, distance=None, expected=None):
    """Measure field-center displacement in camera XY nanometres."""
    n = first.shape[0]
    unit = width / n

    cross = first * second.conj()
    power = np.abs(cross)
    floor = max(float(power.mean()) * 0.04, 1e-12)
    cross /= (power + floor) ** 0.75

    corr = fft.irfft2(cross)
    x = fft.fftfreq(n) * width
    y = x.copy()

    if expected is None:
        r2 = x[None, :] ** 2 + y[:, None] ** 2
        allowed = (
            (r2 > (0.75 * distance) ** 2)
            & (r2 < (1.25 * distance) ** 2)
        )
    else:
        expected = np.asarray(expected, dtype=float)

        # Unwrap periodic correlation around the commanded displacement.
        x += width * np.rint((expected[0] - x) / width)
        y += width * np.rint((expected[1] - y) / width)

        allowed = (
            (x[None, :] - expected[0]) ** 2
            + (y[:, None] - expected[1]) ** 2
        ) < (0.055 * width) ** 2

    if not allowed.any():
        return np.zeros(2), 0.0

    row, col = np.unravel_index(
        np.argmax(np.where(allowed, corr, -np.inf)),
        corr.shape,
    )

    values = corr[allowed]
    peak = float(corr[row, col])
    score = (
        (peak - float(values.mean()))
        / max(float(values.std()), 1e-12)
    )

    def subpixel(left, right):
        denominator = 2.0 * peak - float(left) - float(right)
        if denominator <= 0:
            return 0.0
        return float(np.clip(
            0.5 * (float(right) - float(left)) / denominator,
            -0.75,
            0.75,
        ))

    dx = subpixel(
        corr[row, col - 1],
        corr[row, (col + 1) % n],
    )
    dy = subpixel(
        corr[row - 1, col],
        corr[(row + 1) % n, col],
    )

    displacement = np.array([
        x[col] + dx * unit,
        y[row] + dy * unit,
    ])

    return displacement, float(score)


def _calibrate(base, width, move, take, diag):
    """Measure both stage axes and verify their diagonal closure."""
    for attempt, fraction in enumerate((0.21, 0.105), start=1):
        diag["calibration_attempts"] = attempt
        step = fraction * width

        travel = []
        shifts = []
        scores = []

        previous = base
        last = np.zeros(2)

        for target in ((step, 0.0), (step, step)):
            pos = move(target)
            delta = pos - last
            distance = float(np.linalg.norm(delta))

            if not 0.70 * step < distance < 1.18 * step:
                break

            image, safe = take(1024)
            current = _signature(image, safe)

            shift, score = _register(
                previous,
                current,
                width,
                distance=distance,
            )

            travel.append(delta)
            shifts.append(shift)
            scores.append(score)

            previous = current
            last = pos

        if len(scores) != 2:
            continue

        travel = np.asarray(travel)
        if abs(np.linalg.det(travel)) < 0.5 * step ** 2:
            continue

        # Solve using measured travel so backlash does not enter the gain.
        axes = np.linalg.solve(travel, np.asarray(shifts)).T
        gains = np.linalg.norm(axes, axis=0)

        if not np.isfinite(gains).all() or min(gains) < 1e-6:
            continue

        error = (
            abs(float(axes[:, 0] @ axes[:, 1]))
            / float(np.prod(gains))
        )

        diag.update(
            calibration_peak_score=float(min(scores)),
            axis_orthogonality_error=float(error),
            axis_gains=gains.tolist(),
        )

        if (
            min(scores) < 8.0
            or error >= 0.05
            or np.max(np.abs(gains - 1.0)) > 0.05
        ):
            continue

        # This registration is independent of the two single-axis fits.
        diagonal, quality = _register(
            base,
            current,
            width,
            distance=float(np.linalg.norm(pos)),
        )

        residual = float(np.linalg.norm(diagonal - axes @ pos))
        diag["closure_nm"] = residual
        diag["closure_peak_score"] = float(quality)

        if quality >= 8.0 and residual < 2.5 * width / 1024:
            return axes

    return None


def _parts(mask, min_area, max_area):
    """Separate overlapping grains with distinct distance maxima."""
    area = int(mask.sum())

    if area < max(35, 1.4 * min_area) or min(mask.shape) < 6:
        return [mask]

    distance = ndi.gaussian_filter(
        ndi.distance_transform_edt(mask), 0.8
    )
    maximum = float(distance.max())

    if maximum < 2.5:
        return [mask]

    peaks = h_maxima(
        distance,
        max(1.0, 0.20 * maximum),
    ) & mask

    seeds, count = ndi.label(peaks)

    if count < 2 or count > 24:
        return [mask]

    # An elongated rod can have several maxima along its spine.
    if area <= max_area and maximum < 0.15 * math.sqrt(area):
        return [mask]

    labels = watershed(-distance, seeds, mask=mask)
    return [labels == i for i in range(1, count + 1)]


def _detect(image, safe, px, sizes, aspects):
    """Measure particle silhouettes using masked local background estimates."""
    lo, hi = np.asarray(sizes) / px
    amin = math.pi * lo ** 2 / 4.0
    amax = math.pi * hi ** 2 / 4.0

    n = image.shape[0]
    k = n // safe.shape[0]
    mask = safe.repeat(k, axis=0).repeat(k, axis=1)

    if not mask.any():
        return

    # Estimate robust block medians exclusively from illuminated pixels.
    block = 2 ** int(np.clip(
        round(math.log2(max(32.0, 2.0 * hi))),
        5,
        8,
    ))
    m = n // block

    samples = np.where(
        mask[::2, ::2],
        image[::2, ::2],
        np.nan,
    )
    cells = samples.reshape(
        m, block // 2, m, block // 2
    ).transpose(0, 2, 1, 3)
    cells = cells.reshape(m, m, -1)

    valid = np.isfinite(cells).any(axis=2)
    if not valid.any():
        return

    bg = np.zeros((m, m), dtype=np.float32)
    bg[valid] = np.nanmedian(cells[valid], axis=1)

    if not valid.all():
        nearest = ndi.distance_transform_edt(
            ~valid,
            return_distances=False,
            return_indices=True,
        )
        bg = bg[tuple(nearest)]

    bg = ndi.zoom(
        ndi.gaussian_filter(bg, 0.75),
        block,
        order=1,
        mode="nearest",
        grid_mode=True,
        prefilter=False,
    )

    # Fractional absorption makes contrast comparable across the field.
    signal = (bg - image) / np.maximum(bg, 1.0)
    signal[~mask] = 0.0

    sigma = float(np.clip(lo / 15.0, 0.62, 1.1))
    signal = ndi.gaussian_filter(signal, sigma)

    sample = signal[::2, ::2][mask[::2, ::2]]
    baseline = float(np.median(sample))
    signal -= baseline
    sample -= baseline

    noise = max(
        1e-7,
        1.4826 * float(np.median(np.abs(sample))),
    )

    bright, dark = np.percentile(sample, [0.02, 99.98])

    # Bright-field TEM normally produces dark particle silhouettes.
    if -bright > 1.35 * dark:
        signal *= -1.0

    # A noise-relative seed threshold preserves faint particles even
    # when dense grains have substantially stronger absorption.
    structure = np.ones((3, 3), dtype=np.uint8)
    labels, _ = ndi.label(
        (signal > 3.2 * noise) & mask,
        structure=structure,
    )
    interior = ndi.binary_erosion(mask, structure=structure)

    for index, bounds in enumerate(ndi.find_objects(labels), 1):
        if bounds is None:
            continue

        ys, xs = bounds
        h = ys.stop - ys.start
        w = xs.stop - xs.start

        if (
            min(h, w) < 2
            or h * w < max(5, 0.32 * amin)
            or h * w > 80.0 * amax
        ):
            continue

        pad = max(5, int(0.2 * max(h, w)))
        y = max(0, ys.start - pad)
        x = max(0, xs.start - pad)
        region = np.s_[y:ys.stop + pad, x:xs.stop + pad]

        patch = signal[region]
        ids = labels[region]
        seed = ids == index

        if (
            seed.sum() < max(5, 0.30 * amin)
            or not interior[region][seed].all()
        ):
            continue

        outside = (ids == 0) & mask[region]
        if outside.sum() < 8:
            continue

        base = float(np.median(patch[outside]))
        amplitude = float(np.percentile(patch[seed], 70)) - base

        if amplitude < 4.0 * noise:
            continue

        # Refine the boundary at the individual grain's half contrast.
        level = base + max(0.49 * amplitude, 2.0 * noise)
        local, _ = ndi.label(
            (patch >= level) & (seed | outside),
            structure=structure,
        )

        overlap = np.bincount(local[seed])[1:]
        if not overlap.size or overlap.max() == 0:
            continue

        grain = ndi.binary_fill_holes(
            local == 1 + int(np.argmax(overlap))
        )

        if not interior[region][grain].all():
            continue

        for part in _parts(grain, amin, amax):
            rows, cols = np.nonzero(part)
            area = len(rows)

            if not max(6, amin) <= area <= amax:
                continue

            coords = np.column_stack((cols, rows))
            center = coords.mean(axis=0)
            centered = coords - center

            covariance = (
                centered.T @ centered / area
                + np.eye(2) / 12.0
            )
            minor, major = np.linalg.eigvalsh(covariance)
            aspect = math.sqrt(major / minor)

            ratio = (
                1.0 / aspect if aspects[1] <= 1.0 else aspect
            )
            fill = area / (
                4.0 * math.pi * math.sqrt(major * minor)
            )

            if (
                not aspects[0] <= ratio <= aspects[1]
                or fill < 0.60
            ):
                continue

            offset = center + [x, y] - (n - 1) / 2.0
            diameter = 2.0 * math.sqrt(area / math.pi)

            quality = (
                min(1.0, amplitude / (9.0 * noise))
                * fill
                * (1.0 - np.max(np.abs(offset)) / n)
            )

            yield (
                offset * px,
                float(diameter * px),
                float(quality),
            )


def _merge(found, px):
    """Suppress duplicate observations across overlapping fields."""
    if not found:
        return []

    xy = np.array([item[0] for item in found])
    tree = cKDTree(xy)
    used = set()
    result = []

    for i in sorted(range(len(found)), key=lambda j: -found[j][2]):
        if i in used:
            continue

        result.append(xy[i])
        radius = max(2.0 * px, 3.0 + 0.36 * found[i][1])

        for j in tree.query_ball_point(xy[i], radius):
            # Preserve distinct neighboring grains in the same image.
            if found[i][3] == found[j][3]:
                continue

            tolerance = max(
                2.0 * px,
                3.0 + 0.36 * min(found[i][1], found[j][1]),
            )

            if np.linalg.norm(xy[i] - xy[j]) <= tolerance:
                used.add(j)

    return result


def run(microscope, **params) -> dict:
    sizes = tuple(map(float, params["size_nm"]))
    aspects = tuple(map(float, params["aspect"]))

    for low, high in (sizes, aspects):
        if not (0 <= low <= high < math.inf and high > 0):
            raise ValueError("Invalid particle size or aspect interval")

    start = time.monotonic()
    stage = microscope.specimen.stage
    optics = microscope.optics
    mag = optics.magnification
    focus = optics.focusing.tem

    initial = stage.position
    origin = np.array(
        [initial.x, initial.y], dtype=float
    ) * 1e9

    mags = [
        value for value in mag.available_values
        if float(value.nominal) > 0
    ]

    diag = {
        "frames": 0,
        "fields": 0,
        "unregistered_fields": 0,
    }
    found = []
    px = 0.0

    def budget():
        if time.monotonic() - start >= 90.0:
            raise _Incomplete("Acquisition time limit reached")

    def move(delta):
        budget()
        x, y = (origin + delta) * 1e-9

        stage.absolute_move(StagePosition(
            x=float(x),
            y=float(y),
            a=0.0,
        ))

        p = stage.position
        return np.array([p.x, p.y], dtype=float) * 1e9 - origin

    def read(n, exposure):
        budget()

        frame = microscope.acquisition.acquire_camera_image(
            CameraType.BM_CETA,
            int(n),
            float(exposure),
        )
        diag["frames"] += 1

        a = np.asarray(frame.data, dtype=np.float32)
        pixel = float(frame.metadata.binary_result.pixel_size.x) * 1e9

        if (
            a.shape != (n, n)
            or not 0 < pixel < math.inf
            or not np.isfinite(a).all()
        ):
            raise _Incomplete("Invalid detector geometry or data")

        full, safe, fraction, corners, level = _illumination(a)
        peak = float(a.max())

        limit = (
            65000.0
            if frame.data.dtype == np.uint16
            else 239000.0
        )

        diag.update(
            lit_fraction=float(fraction),
            corner_ratio=float(corners),
            peak_counts=peak,
            exposure_s=float(exposure),
        )

        return a, pixel * n, safe, full, level, peak >= limit

    def choose(target):
        return min(
            mags,
            key=lambda value: abs(
                math.log(float(value.nominal) / target)
            ),
        )

    def pilot():
        """Establish illuminated coverage and empirical exposure gain."""
        desired = min(
            6000.0,
            max(3350.0, 2048.0 * sizes[0] / 6.0),
        )

        # Use nominal detector geometry only for the first estimate.
        # Every subsequent field measurement comes from live metadata.
        selected = choose(60e6 / desired)
        mag.value = selected

        # Start above C2 crossover on the spread side of the lens.
        spread = min(0.47, 0.000038 * desired)
        exposure = 0.012

        for attempt in range(7):
            optics.intensity = float(0.48 + spread)

            _, width, _, full, level, clipped = read(
                512, exposure
            )

            diag.update(
                intensity=float(0.48 + spread),
                field_nm=float(width),
                pilot_attempts=attempt + 1,
            )

            if level < 10.0:
                # A tiny bright disc can occupy less than one percentile.
                if diag["peak_counts"] > 1000.0 and spread < 0.47:
                    spread = min(0.47, spread * 1.8)
                    if clipped:
                        exposure = max(0.001, exposure / 4.0)
                else:
                    exposure = min(1.0, exposure * 10.0)
                    if attempt > 0:
                        spread *= 0.75
                continue

            if not full:
                diameter = width * math.sqrt(
                    4.0 * diag["lit_fraction"] / math.pi
                )
                diag["measured_beam_diameter_nm"] = float(diameter)

                if spread < 0.47:
                    # Aim for 1.5 times the field diagonal.
                    gain = max(
                        1.32,
                        2.12 * width / max(diameter, 1.0),
                    )
                    spread = min(0.47, spread * gain)
                else:
                    # Fit the detector square inside the measured disc.
                    higher = choose(
                        float(selected.nominal)
                        * width / max(0.62 * diameter, 1.0)
                    )

                    if higher.nominal <= selected.nominal:
                        break

                    selected = higher
                    mag.value = selected

                if clipped:
                    exposure = max(0.001, exposure / 4.0)
                continue

            if clipped:
                exposure = max(
                    0.001,
                    exposure * min(
                        0.4, 40000.0 / diag["peak_counts"]
                    ),
                )
                continue

            if attempt == 0 and width > desired * 1.12:
                higher = choose(
                    float(selected.nominal) * width / desired
                )
                if higher.nominal > selected.nominal:
                    selected = higher
                    mag.value = selected
                    continue

            if level < 500.0 and exposure < 0.5:
                exposure = min(
                    0.5, exposure * 6000.0 / level
                )
                continue

            diag["pilot_lit_fraction"] = diag["lit_fraction"]
            diag["pilot_corner_ratio"] = diag["corner_ratio"]

            # Binned detector counts scale approximately with pixel area.
            # The first acquisition at each resolution verifies this gain.
            return width, exposure * 24000.0 / level

        raise _Incomplete(
            "Could not establish a fully lit unsaturated field"
        )

    with ExitStack() as restore:
        restore.callback(setattr, focus, "defocus", focus.defocus)
        restore.callback(setattr, optics, "intensity", optics.intensity)
        restore.callback(setattr, mag, "value", mag.value)
        restore.callback(
            stage.absolute_move,
            StagePosition(
                x=float(initial.x),
                y=float(initial.y),
                a=0.0,
            ),
        )

        try:
            if abs(float(initial.a or 0.0)) > 1e-9:
                stage.absolute_move(StagePosition(a=0.0))

            focus.defocus = 0.0
            width, dose = pilot()

            px = width / 2048.0
            diag["pixel_size_nm"] = float(px)
            exposures = {}

            def take(n):
                exposure = exposures.get(
                    n,
                    min(
                        3.0,
                        max(0.001, dose * (n / 512.0) ** 2),
                    ),
                )

                for _ in range(3):
                    a, field, safe, full, level, clipped = read(
                        n, exposure
                    )

                    if abs(field / width - 1.0) > 0.005:
                        raise _Incomplete("Pixel scale changed")

                    if clipped:
                        exposure = max(
                            0.001,
                            exposure * min(
                                0.4,
                                28000.0 / diag["peak_counts"],
                            ),
                        )
                        continue

                    if level < 2500.0 and exposure < 3.0:
                        exposure = min(
                            3.0,
                            exposure * 18000.0 / max(level, 1.0),
                        )
                        continue

                    if full and level >= 250.0:
                        exposures[n] = exposure
                        return a, safe

                    break

                raise _Incomplete(
                    "Lost illumination or usable exposure"
                )

            # Reuse the central detection image for calibration when
            # the sampling requirement calls for a three-by-three grid.
            base = take(2048) if width < 4500.0 else None
            anchor = _signature(
                *(base if base is not None else take(1024))
            )

            axes = _calibrate(
                anchor, width, move, take, diag
            )

            if axes is None:
                # Discard the failed fit completely. Never orthogonalize
                # parallel correlation vectors into a fabricated rotation.
                axes = np.eye(2)
                diag["reason"] = (
                    "Unverified orientation, using nominal axes"
                )

            inverse = np.linalg.inv(axes)

            # Project the requested stage square into camera coordinates.
            extent = 3000.0 * np.abs(axes).sum(axis=1)

            elongation = (
                aspects[1]
                if aspects[1] > 1.0
                else 1.0 / max(0.02, aspects[0])
            )

            margin = min(
                0.16 * width,
                max(35.0, 0.55 * sizes[1] * math.sqrt(elongation)),
            )

            usable = 0.465 * width - margin
            reach = np.maximum(0.0, extent - usable)
            stride = min(0.82 * width, 2.0 * usable)

            counts = (
                1 + np.ceil(2.0 * reach / stride).astype(int)
            )

            diag["planned_fields"] = int(np.prod(counts))

            if max(counts) > 3:
                diag["reason"] = (
                    "Grid exceeds the acquisition budget"
                )
                counts = np.minimum(counts, 3)
                reach = np.minimum(reach, stride)

            grid = [
                np.linspace(-r, r, int(c))
                for r, c in zip(reach, counts)
            ]

            plan = [
                np.array([x, y])
                for y in grid[1]
                for x in grid[0]
            ]
            plan.sort(key=np.linalg.norm)

            references = [
                (np.zeros(2), np.zeros(2), anchor)
            ]

            if sizes[0] > 0.0 and sizes[0] / px < 5.0:
                diag["reason"] = (
                    "Insufficient sampling at lower size limit"
                )

            for index, target in enumerate(plan):
                if (
                    base is not None
                    and np.linalg.norm(target) < 1e-6
                ):
                    image, safe = base
                    actual = np.zeros(2)
                    weight = 1.0

                else:
                    predicted = axes @ move(inverse @ target)
                    image, safe = take(2048)
                    signature = _signature(image, safe)

                    estimates = []
                    neighbors = sorted(
                        references,
                        key=lambda item: np.linalg.norm(
                            predicted - item[0]
                        ),
                    )

                    for prior, center, reference in neighbors[:5]:
                        delta = predicted - prior

                        if np.max(np.abs(delta)) > 0.87 * width:
                            continue

                        shift, quality = _register(
                            reference,
                            signature,
                            width,
                            expected=delta,
                        )

                        if quality >= 8.0:
                            estimates.append((
                                quality,
                                center + shift,
                            ))

                        if quality > 20.0:
                            break

                    if estimates:
                        actual = max(
                            estimates,
                            key=lambda pair: pair[0],
                        )[1]

                        references.append((
                            predicted,
                            actual,
                            signature,
                        ))
                        weight = 1.0

                    else:
                        # Retain observations in the measured stage
                        # frame while reporting the missing registration.
                        actual = predicted
                        weight = 0.5
                        diag["unregistered_fields"] += 1

                diag["fields"] += 1

                for offset, diameter, quality in _detect(
                    image, safe, px, sizes, aspects
                ):
                    relative = inverse @ (actual + offset)

                    if np.max(np.abs(relative)) > 3000.0:
                        continue

                    found.append((
                        origin + relative,
                        diameter,
                        weight * quality,
                        index,
                    ))

        except _Incomplete as exc:
            diag["reason"] = str(exc)

    positions = sorted(
        point.tolist() for point in _merge(found, px)
    )

    result = {"positions_nm": positions}

    if "reason" in diag or diag["unregistered_fields"]:
        diag["elapsed_s"] = round(time.monotonic() - start, 3)
        result.update(
            reliable=False,
            diagnostics=diag,
        )

    return result
