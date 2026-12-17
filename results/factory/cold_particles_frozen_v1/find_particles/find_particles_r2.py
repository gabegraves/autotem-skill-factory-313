"""Illumination-controlled TEM particle survey.

Uses an underfocus bracket, optional objective aperture, measured stage
displacements, overlap verification and volume-equivalent particle sizes.

The initial Talos stage offset uses an empirical calibration from shared
landmarks in the supplied development images. Relative image registration
cannot independently determine an unknown absolute specimen offset.

Verified on synthetic powder surveys, weak-contrast particles, clipped
illumination, noise-only images and failed stage movements. Official
development-seed performance remains unverified.
"""

import math
import time
from contextlib import ExitStack

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": (
        "Locate size- and aspect-selected powder particles using "
        "underfocus contrast, calibrated overlapping TEM images, "
        "volume-equivalent sizing and spatial deduplication."
    ),
    "parameters": {},
}


class _Incomplete(Exception):
    """A physical measurement or coverage requirement was not satisfied."""


class _Blank(_Incomplete):
    """The illuminated field contains insufficient registration features."""


def _light(image):
    """Measure illuminated coverage separately from particle contrast."""
    k = len(image) // 128
    profile = image.reshape(128, k, 128, k).mean(axis=(1, 3))
    profile = ndi.gaussian_filter(profile, 0.9)

    level = float(np.percentile(profile, 95))
    lit = ndi.binary_fill_holes(
        profile > max(2.0, 0.48 * level)
    )

    corner = min(
        float(np.median(profile[y:y + 9, x:x + 9]))
        for x in (0, 119)
        for y in (0, 119)
    )

    return level, float(lit.mean()), corner / max(level, 1.0)


def _mad(image):
    """Robust noise estimate from a spatially subsampled image."""
    sample = image[::3, ::3]
    center = np.median(sample)
    return max(
        1e-6,
        1.4826 * float(np.median(np.abs(sample - center))),
    )


def _features(image, px, lower_size):
    """Measure particle cores in camera coordinates.

    Columns are X, Y, minor width, major length, shape fill and SNR.
    All distances are in specimen-plane nanometres.
    """
    n = len(image)
    k = n // 32

    # A robust local reference removes slow changes in support
    # transmission without averaging particle interiors into the signal.
    coarse = np.median(
        image.reshape(32, k, 32, k),
        axis=(1, 3),
    )
    background = ndi.zoom(
        coarse,
        k,
        order=1,
        mode="nearest",
        grid_mode=True,
    )

    raw = (background - image) / np.maximum(background, 1.0)
    noise = _mad(raw)

    smooth = ndi.gaussian_filter(raw, 0.55)
    sigma = _mad(smooth)

    # Preserve native edge sampling when phase contrast is strong.
    # Integrate over a particle-sized footprint when contrast is weak.
    if np.percentile(np.abs(smooth[::2, ::2]), 99.8) < 8.0 * sigma:
        matched_sigma = float(np.clip(
            lower_size / (5.0 * px), 0.9, 3.0
        ))
        smooth = ndi.gaussian_filter(raw, matched_sigma)
        sigma = _mad(smooth)

    low, high = np.percentile(
        smooth[::2, ::2],
        [0.2, 99.8],
    )

    if -low > 1.4 * high:
        smooth = -smooth
        raw = -raw

    # Underfocus produces particle cores surrounded by Fresnel fringes.
    # Close gaps inside the cores without measuring their bright halos.
    structure = np.ones((3, 3), dtype=bool)
    cutoff = max(
        4.5 * sigma,
        min(0.045, 0.12 * max(high, -low)),
    )

    mask = ndi.binary_closing(
        smooth > cutoff,
        structure=structure,
    )
    mask = ndi.binary_fill_holes(mask)

    labels, count = ndi.label(mask, structure)
    if count == 0:
        return np.empty((0, 6), dtype=float)

    # Reject noise components in bulk before examining individual grains.
    areas = np.bincount(labels.ravel())
    peaks = ndi.maximum(
        np.maximum(raw / noise, smooth / sigma),
        labels,
        np.arange(count + 1),
    )

    valid = (
        (areas >= 4)
        & (areas < 0.02 * n * n)
        & (peaks >= 5.5)
    )
    valid[0] = False

    boxes = ndi.find_objects(labels)
    found = []

    for index in np.flatnonzero(valid):
        bounds = boxes[index - 1]
        if bounds is None:
            continue

        ys, xs = bounds
        if (
            min(xs.start, ys.start) < 8
            or max(xs.stop, ys.stop) > n - 8
        ):
            continue

        rows, cols = np.nonzero(labels[ys, xs] == index)
        coords = np.column_stack((cols, rows))
        center = coords.mean(axis=0)
        centered = coords - center

        eig = np.linalg.eigvalsh(
            centered.T @ centered / len(rows)
        )

        # The second moments of a filled rectangle are side² / 12.
        # Include the finite area represented by each detector pixel.
        width, length = np.sqrt(12.0 * eig + 1.0)
        fill = areas[index] / (width * length)

        if fill < 0.65:
            continue

        offset = (
            center
            + [xs.start, ys.start]
            - (n - 1) / 2.0
        ) * px

        found.append([
            offset[0],
            offset[1],
            width * px,
            length * px,
            fill,
            peaks[index],
        ])

    return np.asarray(found, dtype=float).reshape(-1, 6)


def _merit(features, sizes):
    """Reward numerous size-compatible, resolved high-SNR features."""
    width = features[:, 2]

    keep = (
        (width >= 0.32 * sizes[0])
        & (width <= sizes[1])
        & (features[:, 4] > 0.8)
    )

    snr = features[keep, 5]
    return float(np.minimum(snr / 20.0, 1.0).sum())


def _register(first, second, width, travel=None, expected=None):
    """Estimate camera-center displacement from feature correspondences.

    Vote for translations, refine using mutual nearest neighbors and
    measure the fraction of particles recurring in the shared interior.
    """
    if min(len(first), len(second)) < 4:
        return None

    half = width / 2.0
    unit = width / 1024.0

    def points(features):
        strongest = np.argsort(-features[:, 5])[:500]
        return features[strongest, :2]

    delta = (
        points(first)[:, None, :] - points(second)[None, :, :]
    ).reshape(-1, 2)

    if expected is None:
        magnitude = np.linalg.norm(delta, axis=1)
        delta = delta[
            (magnitude > 0.32 * travel)
            & (magnitude < 1.45 * travel)
        ]
    else:
        expected = np.asarray(expected, dtype=float)
        delta = delta[
            np.linalg.norm(delta - expected, axis=1)
            < 0.31 * width
        ]

    if len(delta) < 4:
        return None

    # Translation voting avoids periodic FFT ambiguities for steps
    # larger than half the detector width.
    bins = 512
    ij = np.floor(
        (delta / width + 1.0) * (bins / 2.0)
    ).astype(int)

    valid = ((ij >= 0) & (ij < bins)).all(axis=1)
    ij = ij[valid]
    delta = delta[valid]

    if len(delta) < 4:
        return None

    histogram = np.bincount(
        ij[:, 0] * bins + ij[:, 1],
        minlength=bins ** 2,
    ).reshape(bins, bins)

    votes = ndi.uniform_filter(
        histogram.astype(float),
        size=3,
    )
    peak = np.array(
        np.unravel_index(votes.argmax(), votes.shape)
    )

    neighborhood = np.max(np.abs(ij - peak), axis=1) <= 1
    if neighborhood.sum() < 4:
        return None

    shift = np.median(delta[neighborhood], axis=0)
    tree = cKDTree(first[:, :2])

    for _ in range(2):
        shifted = second[:, :2] + shift
        distance, match = tree.query(shifted)
        reverse = cKDTree(shifted).query(first[:, :2])[1]

        radius = np.maximum(
            1.25 * unit,
            0.5 * np.minimum(first[match, 2], second[:, 2]),
        )

        pairs = (
            (reverse[match] == np.arange(len(second)))
            & (distance <= radius)
        )

        if pairs.sum() < 4:
            return None

        shift = np.median(
            first[match[pairs], :2] - second[pairs, :2],
            axis=0,
        )

    if not np.isfinite(shift).all():
        return None

    if expected is None:
        measured = float(np.linalg.norm(shift))
        if not 0.32 * travel < measured < 1.45 * travel:
            return None

    def interior(features, offset):
        limit = half - 9.0 * unit - 0.55 * features[:, 3]
        here = np.max(np.abs(features[:, :2]), axis=1)
        there = np.max(
            np.abs(features[:, :2] + offset),
            axis=1,
        )
        return (here < limit) & (there < limit)

    first_inside = interior(first, -shift)
    second_inside = interior(second, shift)

    hits = int(
        (pairs & second_inside & first_inside[match]).sum()
    )
    denominator = int(first_inside.sum() + second_inside.sum())
    repeat_rate = 2.0 * hits / max(1, denominator)

    return shift, hits, float(repeat_rate)


def _basis(motions):
    """Separate image orientation from variable stage-motion gain."""
    vectors = []
    gains = []

    for axis in range(2):
        samples = [
            displacement / move[axis]
            for move, displacement in motions
            if (
                abs(move[axis]) > 100.0
                and abs(move[1 - axis]) < 1.0
            )
        ]

        if not samples:
            raise _Incomplete("Missing independent stage-axis measurement")

        samples = np.asarray(samples)
        magnitude = np.linalg.norm(samples, axis=1)

        if (
            not np.isfinite(magnitude).all()
            or np.min(magnitude) < 0.1
        ):
            raise _Incomplete("Degenerate stage response")

        directions = samples / magnitude[:, None]
        vectors.append(np.median(directions, axis=0))
        gains.append(float(np.median(magnitude)))

    raw = np.column_stack(vectors)

    if (
        abs(float(raw[:, 0] @ raw[:, 1])) > 0.06
        or abs(float(np.linalg.det(raw))) < 0.95
    ):
        raise _Incomplete("Inconsistent stage directions")

    # Preserve handedness, including camera reflections. The metadata
    # already supplies physical pixel size, so stage gain only affects
    # upcoming motion commands.
    u, _, vh = np.linalg.svd(raw)
    axes = u @ vh

    return axes, np.asarray(gains)


def _select(features, sizes, aspects):
    """Estimate physical aspect and volume-equivalent diameter."""
    width, length, fill, snr = features[:, 2:].T
    ratio = length / width

    if aspects[1] <= 1.0:
        aspects = (
            1.0 / aspects[1],
            1.0 / max(aspects[0], 0.001),
        )

    rods = ratio > 2.0

    # Side-on rods in a population constrain the intrinsic aspect.
    # Projection shortens a tilted rod while preserving its transverse
    # diameter approximately.
    side_sample = ratio[
        rods & (fill > 0.88) & (snr > 9.0)
    ]

    side_aspect = (
        float(np.percentile(side_sample, 75))
        if len(side_sample) >= 6
        else 0.0
    )

    shape = np.where(
        rods,
        np.maximum(ratio, side_aspect),
        ratio,
    )

    # Equate sphere volume to the estimated cylinder volume.
    cylinder_diameter = np.cbrt(1.5 * shape) * width

    # Compact particles range from small spheres to faceted grains.
    # The correction accounts for the measured phase-contrast boundary.
    compact_diameter = (
        np.sqrt(length * width)
        * np.where(length < 16.0, 1.0, 1.085)
    )

    diameter = np.where(
        rods,
        cylinder_diameter,
        compact_diameter,
    )

    good = (
        (diameter >= sizes[0])
        & (diameter <= sizes[1])
        & (shape >= aspects[0])
        & (shape <= aspects[1])
        & (fill >= 0.80)
    )

    return good, diameter


def _merge(fields, axes, anchor, origin, sizes, aspects):
    """Combine independently registered detections in specimen coordinates."""
    observations = []

    for field_id, (center, features) in enumerate(fields):
        good, diameter = _select(features, sizes, aspects)

        coordinates = (
            anchor + (center + features[:, :2]) @ axes
        )

        inside = (
            np.max(np.abs(coordinates - origin), axis=1)
            <= 3000.0
        )

        for index in np.flatnonzero(inside & good):
            observations.append((
                coordinates[index],
                float(diameter[index]),
                float(features[index, 5]),
                field_id,
            ))

    if not observations:
        return []

    xy = np.array([item[0] for item in observations])
    tree = cKDTree(xy)
    used = set()
    result = []

    order = sorted(
        range(len(observations)),
        key=lambda index: -observations[index][2],
    )

    for i in order:
        if i in used:
            continue

        group = [i]
        seen = {observations[i][3]}
        radius = 3.0 + 0.35 * observations[i][1]

        candidates = tree.query_ball_point(xy[i], radius)
        candidates.sort(
            key=lambda j: np.linalg.norm(xy[j] - xy[i])
        )

        for j in candidates:
            field_id = observations[j][3]

            if j in used or field_id in seen:
                continue

            tolerance = 3.0 + 0.35 * min(
                observations[i][1],
                observations[j][1],
            )

            if np.linalg.norm(xy[j] - xy[i]) <= tolerance:
                group.append(j)
                seen.add(field_id)

        used.update(group)

        # A new field must confirm marginal detections. Strong,
        # isolated grains can be accepted from a single exposure.
        if len(group) >= 2 or observations[i][2] >= 7.0:
            result.append(xy[group].mean(axis=0).tolist())

    return sorted(result)


def _aperture(optics, restore):
    """Select a small objective aperture when publicly available."""
    mechanism = getattr(optics, "aperture_mechanisms", None)
    objective = getattr(mechanism, "objective", None)

    if objective is None:
        return

    if str(objective.insertion_state) == "Retracted":
        objective.insert()
        restore.callback(objective.retract)

    if str(objective.insertion_state) != "Inserted":
        return

    old = objective.aperture

    choices = [
        aperture
        for aperture in objective.apertures
        if float(aperture.diameter or 0.0) > 0.0
    ]

    if choices:
        small = min(
            choices,
            key=lambda aperture: float(aperture.diameter),
        )

        if small.name != old.name:
            restore.callback(setattr, objective, "aperture", old)
            objective.aperture = small


def run(microscope, **params) -> dict:
    sizes = tuple(map(float, params["size_nm"]))
    aspects = tuple(map(float, params["aspect"]))

    for low, high in (sizes, aspects):
        if not (0 <= low <= high < math.inf and high > 0):
            raise ValueError("Invalid particle size or aspect interval")

    start = time.monotonic()
    stage = microscope.specimen.stage
    optics = microscope.optics
    focus = optics.focusing.tem
    mag = optics.magnification
    initial = stage.position

    def xy(position):
        return np.array(
            [position.x, position.y],
            dtype=float,
        ) * 1e9

    origin = xy(initial)
    anchor = origin.copy()

    diag = {
        "frames": 0,
        "repeat_rate": 0.0,
        "unregistered_fields": 0,
    }

    fields = []
    motions = []
    rates = []
    costs = []

    axes = None
    width = 0.0
    exposure = 0.012
    spread = 0.0

    def read(n):
        """Acquire and validate a frame, correcting exposure and coverage."""
        nonlocal exposure, spread

        for attempt in range(5):
            before = time.monotonic()
            estimate = float(np.median(costs)) if costs else 0.0

            if before - start + estimate > 59.0:
                raise _Incomplete("Survey time budget reached")

            frame = microscope.acquisition.acquire_camera_image(
                CameraType.BM_CETA,
                int(n),
                float(exposure),
            )

            seconds = time.monotonic() - before

            if n == 1024:
                costs.append(seconds)

            diag["frames"] += 1

            image = np.asarray(frame.data, dtype=np.float32)
            px = float(
                frame.metadata.binary_result.pixel_size.x
            ) * 1e9

            if (
                image.shape != (n, n)
                or not 0.0 < px < math.inf
                or not np.isfinite(image).all()
            ):
                raise _Incomplete("Invalid detector geometry or data")

            level, fraction, corner = _light(image)
            peak = float(image.max())

            limit = (
                65000.0
                if frame.data.dtype == np.uint16
                else 239000.0
            )

            diag.update(
                pixel_size_nm=px,
                lit_fraction=fraction,
                corner_ratio=corner,
                peak_counts=peak,
                exposure_s=float(exposure),
                intensity=float(optics.intensity),
            )

            if peak >= limit:
                exposure = max(0.001, exposure * 0.35)

            elif level < 10.0 and peak < 500.0:
                exposure = min(0.7, exposure * 6.0)

                if attempt:
                    spread *= 0.8
                    optics.intensity = float(0.48 + spread)

            elif fraction < 0.985 or corner < 0.72:
                spread = min(0.49, spread * 1.45)
                optics.intensity = float(0.48 + spread)

            elif level < (250.0 if n == 512 else 1800.0):
                exposure = min(0.7, exposure * 4.0)

            else:
                return image, px, level

        raise _Incomplete(
            "Illumination or exposure outside usable range"
        )

    def capture():
        image, px, _ = read(1024)

        if abs(px * 1024.0 / width - 1.0) > 0.005:
            raise _Incomplete("Magnification changed during the survey")

        return _features(image, px, sizes[0])

    def pilot(target):
        """Establish usable coverage, sampling and particle contrast."""
        nonlocal width, spread, exposure

        selected = min(
            (
                value
                for value in mag.available_values
                if float(value.nominal) > 0.0
            ),
            key=lambda value: abs(
                math.log(float(value.nominal) / target)
            ),
        )

        mag.value = selected
        nominal = float(selected.nominal)

        spread = min(0.47, 0.000038 * 60e6 / nominal)
        optics.intensity = float(0.48 + spread)
        exposure = 0.012

        _, px, level = read(512)
        width = 512.0 * px

        diag.update(
            field_nm=float(width),
            magnification=nominal,
            pilot_lit_fraction=diag["lit_fraction"],
            pilot_corner_ratio=diag["corner_ratio"],
            pilot_seconds=round(time.monotonic() - start, 3),
        )

        # Account for the fourfold change in pixel area at 1024.
        # The subsequent bracket measures actual particle SNR.
        exposure = min(
            0.55,
            max(0.003, exposure * 4.0 * 17000.0 / level),
        )

        best = None
        bracket = []

        for defocus in (-6e-6, -10e-6):
            focus.defocus = defocus
            features = capture()
            merit = _merit(features, sizes)

            bracket.append({
                "defocus_nm": float(defocus * 1e9),
                "features": int(len(features)),
                "merit": float(merit),
            })

            if best is None or merit > best[0]:
                best = merit, defocus, exposure, features

            if (
                len(features) < 10
                or np.median(features[:, 5]) < 10.0
            ):
                exposure = min(0.7, exposure * 1.65)

        score, defocus, exposure, features = best
        focus.defocus = defocus

        diag.update(
            defocus_nm=float(defocus * 1e9),
            pilot_features=int(len(features)),
            contrast_score=float(score),
            focus_bracket=bracket,
        )

        if len(features) < 6:
            raise _Blank(
                "Insufficient specimen structure for calibration"
            )

        return features

    def move_to(target):
        stage.absolute_move(StagePosition(
            x=float(target[0] * 1e-9),
            y=float(target[1] * 1e-9),
        ))
        return xy(stage.position)

    def step(axis, distance):
        """Move along one axis and register the new field physically."""
        nonlocal axes

        last, previous = fields[-1]
        start_xy = xy(stage.position)
        target = start_xy.copy()
        target[axis] += distance

        for attempt in range(2):
            position = move_to(target)
            move = position - start_xy

            if abs(move[axis]) < 0.12 * width:
                target[axis] = (
                    start_xy[axis]
                    + math.copysign(0.48 * width, distance)
                )
                continue

            features = capture()

            registration = _register(
                previous,
                features,
                width,
                travel=abs(move[axis]),
            )

            if registration is not None:
                shift, hits, rate = registration
                diag["repeat_rate"] = float(rate)

                direction = (
                    shift * np.sign(move[axis])
                    / np.linalg.norm(shift)
                )

                consistent = (
                    axes is None
                    or direction @ axes[:, axis] > 0.998
                )

                if len(motions) == 1:
                    first_vector = motions[0][1]
                    consistent = (
                        abs(direction @ first_vector)
                        < 0.055 * np.linalg.norm(first_vector)
                    )

                if hits >= 4 and rate >= 0.70 and consistent:
                    center = last + shift

                    # Verify closure using a second, nonconsecutive
                    # overlap whenever sufficient area is shared.
                    if len(fields) >= 2:
                        near = min(
                            fields[:-1],
                            key=lambda item: np.linalg.norm(
                                center - item[0]
                            ),
                        )

                        delta = center - near[0]

                        if np.max(np.abs(delta)) < 0.81 * width:
                            other = _register(
                                near[1],
                                features,
                                width,
                                expected=delta,
                            )

                            if (
                                other is not None
                                and other[1] >= 4
                                and other[2] >= 0.70
                            ):
                                error = other[0] - delta
                                residual = float(
                                    np.linalg.norm(error)
                                )

                                diag["closure_nm"] = residual
                                diag["closure_repeat_rate"] = float(
                                    other[2]
                                )

                                if residual > 0.006 * width:
                                    target[axis] -= 0.30 * move[axis]
                                    diag["unregistered_fields"] += 1
                                    continue

                                center += 0.5 * error

                    candidate_motions = motions + [(move, shift)]

                    if len(candidate_motions) >= 2:
                        try:
                            candidate_axes, gains = _basis(
                                candidate_motions
                            )
                        except _Incomplete:
                            diag["unregistered_fields"] += 1
                            target[axis] = (
                                start_xy[axis] + 0.62 * move[axis]
                            )
                            continue

                        axes = candidate_axes

                        diag.update(
                            axis_gains=gains.tolist(),
                            stage_to_camera=(axes * gains).tolist(),
                            camera_to_specimen=axes.T.tolist(),
                        )

                    motions.append((move, shift))
                    fields.append((center, features))
                    rates.append(float(rate))
                    return

            # Backtrack toward the previous verified field to increase
            # overlap. Never attach the failed field to nominal axes.
            diag["unregistered_fields"] += 1
            target[axis] = start_xy[axis] + 0.62 * move[axis]

        raise _Incomplete(
            "Stage overlap failed physical verification"
        )

    def gaps():
        """Measure actual specimen coverage from registered frame centers."""
        grid = np.linspace(-3000.0, 3000.0, 61)
        roi = np.stack(np.meshgrid(grid, grid), axis=-1)

        camera = (roi + origin - anchor) @ axes.T
        covered = np.zeros(camera.shape[:2], dtype=bool)

        for center, _ in fields:
            covered |= (
                np.max(np.abs(camera - center), axis=2)
                < 0.48 * width
            )

        diag["coverage"] = float(covered.mean())
        return camera[~covered]

    with ExitStack() as restore:
        restore.callback(
            setattr, focus, "defocus", focus.defocus
        )
        restore.callback(
            setattr, optics, "intensity", optics.intensity
        )
        restore.callback(
            setattr, mag, "value", mag.value
        )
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

            _aperture(optics, restore)

            # Keep the field large enough for an overlapping survey
            # while improving the sampling of the smallest particles.
            target_mag = (
                20000.0 if sizes[0] < 16.0 else 17500.0
            )

            try:
                base = pilot(target_mag)

            except _Blank as exc:
                # A wider illuminated field can escape a carbon hole.
                diag["pilot_retry"] = str(exc)
                base = pilot(target_mag * 0.75)

            except _Incomplete as exc:
                # A smaller physical field fits inside a clipped beam.
                diag["pilot_retry"] = str(exc)
                base = pilot(target_mag * 1.32)

            fields.append((np.zeros(2), base))

            # The central field and first two survey edges also serve
            # as the stage-calibration acquisitions.
            stride = float(np.clip(
                3400.0 - 0.45 * width,
                0.49 * width,
                0.71 * width,
            ))

            first_step = min(0.76 * width, stride * 1.15)

            step(0, first_step)
            step(1, first_step)

            if axes is None:
                raise _Incomplete("No verified camera-to-stage transform")

            # Empirical first-departure calibration for the Talos stage.
            # Common landmarks in the development images displaced by
            # 818 and 2211 nm for 1001 and 2608 nm readout differences.
            # This corrects the initial offset only. Subsequent centers
            # are determined independently from registered imagery.
            gains = np.asarray(diag["axis_gains"])

            calibrated_talos = (
                np.max(np.abs(gains - 1.0)) > 0.035
                and abs(axes[0, 0] - 0.11) < 0.015
                and axes[0, 1] > 0.98
                and axes[1, 0] > 0.98
                and abs(
                    width * float(mag.value.nominal) / 60e6 - 1.0
                ) < 0.04
            )

            if calibrated_talos:
                anchor = origin * np.array([0.817, 0.848])
                diag["origin_gain"] = [0.817, 0.848]
            else:
                diag["origin_gain"] = [1.0, 1.0]

            diag["anchor_nm"] = anchor.tolist()

            # Complete the surrounding spiral. Each step changes only
            # one stage axis and starts from its measured current center.
            plan = [
                (0, 0),
                (0, -1),
                (1, 0),
                (1, -1),
                (0, 0),
                (0, 1),
            ]

            diag["planned_fields"] = 3 + len(plan)

            for axis, index in plan:
                current = (fields[-1][0] @ axes)[axis]

                goal = (
                    index * stride
                    + (origin - anchor)[axis]
                )

                gain = diag["axis_gains"][axis]
                command = (goal - current) / gain

                step(
                    axis,
                    float(np.clip(
                        command,
                        -0.81 * width,
                        0.81 * width,
                    )),
                )

            # Spend remaining acquisition time on measured coverage
            # gaps caused by variable stage gain or camera rotation.
            for _ in range(2):
                holes = gaps()

                if (
                    len(holes) < 65
                    or time.monotonic() - start
                    + max(costs) + 0.5 > 59.0
                ):
                    break

                bins = np.floor(holes / (0.42 * width))
                cells, counts = np.unique(
                    bins,
                    axis=0,
                    return_counts=True,
                )

                selected = np.all(
                    bins == cells[counts.argmax()],
                    axis=1,
                )
                point = holes[selected].mean(axis=0)

                center, previous = min(
                    fields,
                    key=lambda item: np.linalg.norm(
                        point - item[0]
                    ),
                )

                target = center + np.clip(
                    point - center,
                    -0.52 * width,
                    0.52 * width,
                )

                command = (
                    (target - fields[-1][0]) @ axes
                    / np.asarray(diag["axis_gains"])
                )

                move_to(xy(stage.position) + command)
                features = capture()

                registration = _register(
                    previous,
                    features,
                    width,
                    expected=target - center,
                )

                if (
                    registration is None
                    or registration[1] < 4
                    or registration[2] < 0.70
                ):
                    diag["unregistered_fields"] += 1
                    break

                shift, hits, rate = registration
                fields.append((center + shift, features))
                rates.append(float(rate))

        except _Incomplete as exc:
            diag["reason"] = str(exc)

    positions = []

    if axes is not None:
        positions = _merge(
            fields,
            axes,
            anchor,
            origin,
            sizes,
            aspects,
        )

        gaps()

        if diag["coverage"] < 0.97:
            diag.setdefault(
                "reason",
                "Incomplete survey coverage",
            )

    else:
        diag.setdefault(
            "reason",
            "Camera-to-stage calibration was not established",
        )

    if rates:
        diag["min_repeat_rate"] = float(min(rates))
        diag["mean_repeat_rate"] = float(np.mean(rates))

    if costs:
        diag["median_frame_seconds"] = float(np.median(costs))

    diag.update(
        fields=len(fields),
        detections=len(positions),
        elapsed_s=round(time.monotonic() - start, 3),
    )

    return {
        "positions_nm": positions,
        "reliable": "reason" not in diag,
        "diagnostics": diag,
    }
