"""Bright-field TEM particle survey in a 6 um square.

Stage readback and camera pixel-size metadata provide provisional
coordinates from the outset. Specimen texture, independently of particle
detection, calibrates camera orientation and motion gain.

Failed calibration reduces confidence without cancelling the survey.
Split exposures and overlapping fields provide independent detection
checks. Magnification and defocus remain unchanged.

Checked against saved development micrographs and synthetic surveys
with rotation, reflection, fixed patterns, clipping and failed registration.
Not checked: end-to-end performance on the official microscope scorer.
"""

import math
import time
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": (
        "Locate size- and aspect-selected nanoparticles using measured "
        "illumination, texture-calibrated stage motion, overlapping TEM "
        "fields and multiscale detection."
    ),
    "parameters": {},
}


_HALF_ROI = 3000.0
_BUDGET = 58.0
_STRUCTURE = np.ones((3, 3), dtype=bool)


def _z(values):
    """Standardize a filtered image using its central noise distribution."""
    low, middle, high = np.percentile(
        values[::3, ::3], (16, 50, 84)
    )
    sigma = max(float(high - low) / 2.0, 1e-7)
    return (values - float(middle)) / sigma


def _interior(image):
    """Find a concentric illuminated square strictly inside any beam rim."""
    n = len(image)
    k = n // 32
    cells = image.reshape(32, k, 32, k).mean(axis=(1, 3))

    center = float(np.median(cells[13:19, 13:19]))
    reference = max(
        center,
        float(np.percentile(cells, 85)),
        1.0,
    )

    if center < max(2.0, 0.6 * reference):
        return 0

    for cut in range(11):
        interior = cells[cut:32-cut, cut:32-cut]

        if interior.min() < 0.58 * reference:
            continue

        # Leave an extra cell between a cropped ROI and the beam edge.
        margin = k * (cut + int(cut > 0))
        roi = image[margin:n-margin, margin:n-margin]

        if float(np.mean(roi < 0.4 * reference)) < 0.01:
            return len(roi)

    return 0


def _flat(fields):
    """Estimate detector structure shared by stage-shifted images.

    Images are already normalized to fractional deviations from their
    individual background levels. Repeated exposures at a single stage
    position must not dominate the detector estimate.
    """
    independent = []

    for field in fields:
        if all(
            np.linalg.norm(field.pos - other.pos) > 0.08 * field.width
            for other in independent
        ):
            independent.append(field)

    if len(independent) < 3:
        return 0.0, 0.0

    stack = np.stack([field.image for field in independent])

    sample = np.clip(
        stack[:, ::4, ::4], -0.05, 0.05
    )
    sample -= sample.mean(axis=(1, 2), keepdims=True)

    power = float(np.mean(sample**2))
    count = len(stack)

    # Cross-frame covariance estimates the common detector variance.
    shared = (
        count * float(np.mean(sample.mean(axis=0)**2)) - power
    ) / (count - 1)

    fraction = float(np.clip(
        shared / max(power, 1e-12), 0.0, 1.0
    ))

    if fraction < 0.025:
        return 0.0, fraction

    # Shrink a noisy median according to the measured common variance.
    gain = shared / max(
        shared + 1.57 * (power - shared) / count,
        1e-12,
    )

    median = np.median(
        stack, axis=0, overwrite_input=True
    )

    return median * gain, fraction


def _texture(image):
    """Band-pass specimen texture without requiring detected particles."""
    band = (
        ndi.gaussian_filter(image, 0.95)
        - ndi.gaussian_filter(image, 4.0)
    )

    z = np.clip(_z(band), -12.0, 12.0)

    # Preserve weak support texture while emphasizing coherent structure.
    weighted = z * (1.0 + 0.4 * np.abs(z))

    return weighted - weighted.mean()


def _shift(first, second, px, travel):
    """Measure the camera displacement to add to the second image.

    Correlation is linear, with zero padding. The search spans all
    directions and permits empirical departures from nominal motion gain.
    """
    n = len(first)

    norm = math.sqrt(
        float((first * first).sum())
        * float((second * second).sum())
    )

    if norm < 1e-8:
        return None

    cc = fftconvolve(
        first, second[::-1, ::-1], mode="full"
    ) / norm

    middle = n - 1
    coords = np.arange(-middle, middle + 1, dtype=np.float32)
    distance = np.hypot(coords[:, None], coords[None, :])

    if travel < 0.06 * n * px:
        valid = distance < 0.08 * n
    else:
        valid = (
            (distance > 0.68 * travel / px)
            & (distance < 1.32 * travel / px)
        )

    if not valid.any():
        return None

    y, x = np.unravel_index(
        np.argmax(np.where(valid, cc, -np.inf)),
        cc.shape,
    )

    peak = float(cc[y, x])

    if (
        min(x, y, 2 * middle - x, 2 * middle - y) < 1
        or peak <= 0.0
    ):
        return None

    def offset(left, right):
        denominator = max(
            2.0 * peak - float(left) - float(right),
            1e-9,
        )
        return float(np.clip(
            0.5 * (float(right) - float(left)) / denominator,
            -0.5,
            0.5,
        ))

    displacement = px * np.array([
        x - middle + offset(cc[y, x-1], cc[y, x+1]),
        y - middle + offset(cc[y-1, x], cc[y+1, x]),
    ])

    zero = float(cc[middle, middle])

    # Compare against both the sidelobe distribution and the strongest
    # competing displacement outside the local peak.
    valid[
        max(0, y-6):y+7,
        max(0, x-6):x+7,
    ] = False

    side = cc[valid]

    if not side.size:
        return None

    psr = peak / max(float(side.std()), 1e-7)
    distinct = peak > 1.18 * float(side.max())

    supported = bool(
        distinct and psr > 7.0 and peak > 0.015
    )

    return displacement, peak, psr, zero, supported


def _geometry(frames, diag):
    """Measure independent stage axes and check withheld displacements."""
    reference = frames["base"]
    flat, fraction = _flat(list(frames.values()))

    textures = {
        name: _texture(field.image - flat)
        for name, field in frames.items()
    }

    diag["pilot_common_fraction"] = fraction
    diag["pilot_verified"] = False

    measurements = []
    diag["motion"] = measurements

    def measure(first, second):
        delta = frames[second].pos - frames[first].pos
        travel = float(np.linalg.norm(delta))

        result = _shift(
            textures[first],
            textures[second],
            reference.px,
            travel,
        )

        if result is None:
            return None

        shift, peak, psr, zero, supported = result

        measurements.append({
            "pair": [first, second],
            "move_nm": delta.tolist(),
            "shift_nm": shift.tolist(),
            "peak": peak,
            "zero": zero,
            "psr": psr,
            "distinct": supported,
            "gain": (
                float(np.linalg.norm(shift) / travel)
                if travel > reference.px else None
            ),
        })

        if supported and (
            travel < 0.06 * reference.width
            or peak > max(0.0, zero) * 0.2
        ):
            return delta, shift

        return None

    back = (
        measure("base", "return")
        if "return" in frames else None
    )

    names = [
        name for name in ("x", "y", "retry")
        if name in frames
    ]

    axes = []

    for name in names:
        pair = measure("base", name)

        if (
            pair is not None
            and np.linalg.norm(pair[0]) > 0.1 * reference.width
        ):
            axes.append(pair)

    if len(axes) < 2:
        diag["calibration_issue"] = "Insufficient texture translations"
        return None

    moves, shifts = map(np.asarray, zip(*axes))

    if np.linalg.cond(moves) > 4.0:
        diag["calibration_issue"] = "Dependent stage translations"
        return None

    matrix = np.linalg.lstsq(
        moves, shifts, rcond=None
    )[0].T

    gains = np.linalg.norm(matrix, axis=0)
    cosine = float(
        matrix[:, 0] @ matrix[:, 1]
        / max(float(gains.prod()), 1e-9)
    )

    diag.update(
        gains=gains.tolist(),
        axis_cosine=cosine,
    )

    if (
        np.max(np.abs(gains - 1.0)) > 0.25
        or abs(cosine) > 0.13
    ):
        diag["calibration_issue"] = "Inconsistent camera axes"
        return None

    tolerance = max(
        2.5 * reference.px,
        0.005 * reference.width,
    )

    residual = np.linalg.norm(
        moves @ matrix.T - shifts, axis=1
    )

    if residual.max() > tolerance:
        diag["calibration_issue"] = "Large motion-fit residual"
        return None

    # Cross-correlate image pairs excluded from the base-to-axis fit.
    checks = []

    for i, first in enumerate(names):
        for second in names[i+1:]:
            pair = measure(first, second)

            if pair is not None:
                checks.append(float(np.linalg.norm(
                    matrix @ pair[0] - pair[1]
                )))

    near_unit = bool(
        np.max(np.abs(gains - 1.0)) <= 0.05
    )

    closure = bool(
        checks and max(checks) <= tolerance
    )

    diag.update(
        closure_nm=checks,
        metadata_agreement=near_unit,
    )

    # A gain outside the metadata tolerance needs corroboration from
    # a third, different physical baseline.
    if checks and not closure:
        diag["calibration_issue"] = "Cross-axis closure failed"
        return None

    if not near_unit and (not closure or len(axes) < 3):
        diag["calibration_issue"] = "Unconfirmed non-unit gain"
        return None

    if back is not None:
        diag["return_residual_nm"] = float(np.linalg.norm(
            matrix @ back[0] - back[1]
        ))

    diag["pilot_verified"] = bool(
        closure
        and back is not None
        and diag["return_residual_nm"] <= tolerance
        and np.linalg.norm(back[0]) < 0.04 * reference.width
    )

    if diag["pilot_verified"]:
        diag.pop("calibration_issue", None)

    return matrix


def _detect(image, px, minimum):
    """Detect dark particles and measure local half-height geometry.

    Each row contains camera x and y offsets in nm, estimated equivalent
    diameter in nm, major/minor aspect ratio and matched-filter SNR.
    """
    target = float(np.clip(
        minimum / (math.sqrt(8.0) * px),
        0.9,
        6.0,
    ))

    k = int(math.ceil(4.0 * target)) * 2 + 1

    background = ndi.uniform_filter(
        ndi.uniform_filter(image, k), k
    )

    contrast = background - image

    fine = _z(ndi.gaussian_filter(contrast, 0.65))
    score = fine.copy()

    # Estimate noise separately for each matched integration scale.
    scales = (
        max(1.05, 0.60 * target),
        max(1.65, target),
        max(2.65, 1.55 * target),
    )

    for sigma in scales:
        blur = ndi.gaussian_filter(
            image, sigma, truncate=3.0
        )

        response = _z(background - blur)
        np.maximum(score, response, out=score)

    support = (
        (fine > 2.55)
        | ((score > 4.0) & (fine > 1.1))
    )

    labels, count = ndi.label(support, _STRUCTURE)

    if not count:
        return np.empty((0, 5), dtype=float)

    boxes = ndi.find_objects(labels)

    seeds = (
        (score >= 3.85)
        & (score == ndi.maximum_filter(score, 5))
    )

    result = []
    n = len(image)

    for label in np.unique(labels[seeds]):
        if label == 0:
            continue

        bounds = boxes[label - 1]

        if bounds is None:
            continue

        ys, xs = bounds

        if min(
            xs.start, ys.start, n - xs.stop, n - ys.stop
        ) < 3:
            continue

        x0, y0 = xs.start - 2, ys.start - 2

        cut = np.s_[
            y0:ys.stop+2,
            x0:xs.stop+2,
        ]

        region = labels[cut] == label
        core = fine[cut]

        height = float(np.percentile(core[region], 95))

        if height < 2.55:
            continue

        # A relative contour avoids systematically shrinking faint
        # particles under a fixed per-pixel significance threshold.
        shell = ndi.binary_dilation(region, iterations=2)

        weights = (
            np.clip(2.0 * core / height - 0.5, 0.0, 1.0)
            * shell
        )

        weights[(labels[cut] != 0) & ~region] = 0.0

        connected = ndi.binary_propagation(
            region, mask=weights > 0.0
        )

        weights *= connected

        mass = float(weights.sum())

        if mass < 1.5:
            continue

        y, x = np.nonzero(weights)
        w = weights[y, x].astype(float)

        points = np.column_stack((x, y))
        center = np.average(points, weights=w, axis=0)
        delta = points - center

        covariance = (delta.T * w) @ delta / w.sum()

        # Include the second moment within an individual detector pixel.
        minor, major = (
            np.linalg.eigvalsh(covariance) + 1.0 / 12.0
        )

        aspect = math.sqrt(major / minor)

        if aspect > 2.0:
            # Volume-equivalent diameter of a projected cylinder.
            width = math.sqrt(12.0 * minor)
            length = math.sqrt(12.0 * major)
            diameter = (
                1.5 * width**2 * length
            ) ** (1.0 / 3.0)
        else:
            # Correct the half-height diameter of a projected sphere
            # for the fine smoothing kernel and thickness profile.
            diameter = math.sqrt(
                max(1.0, 4.0 * mass / math.pi - 1.6)
            ) * 2.0 / math.sqrt(3.0)

        offset = (
            center + [x0, y0] - (n - 1) * 0.5
        ) * px

        result.append([
            float(offset[0]),
            float(offset[1]),
            float(diameter * px),
            float(aspect),
            float(score[cut][region].max()),
        ])

    return np.asarray(result, dtype=float).reshape(-1, 5)


def _merge(fields, matrix, origin, sizes, aspects, diag):
    """Combine physical coordinates and independently recurring features.

    Weak seeds require another observation. Strong single-view detections
    remain eligible throughout the survey, including its outer boundary.
    """
    inverse = np.linalg.inv(matrix)
    candidates = []

    for field_id, field in enumerate(fields):
        # The readback is the physical tile center. Only the camera
        # displacement needs transforming into stage coordinates.
        coordinates = (
            field.pos + field.features[:, :2] @ inverse.T
        )

        for point, row in zip(coordinates, field.features):
            if np.max(np.abs(point - origin)) <= _HALF_ROI + 25.0:
                candidates.append((
                    point,
                    field_id,
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                ))

    diag["candidate_count"] = len(candidates)
    diag["overlap_pairs"] = 0
    diag["split_pairs"] = 0

    if not candidates:
        return []

    points = np.asarray([item[0] for item in candidates])
    tree = cKDTree(points)

    used = set()
    matches = []
    split_hits = 0
    output = []

    # Prefer finer sampling when the same specimen was also seen during
    # calibration. Within a resolution, start from the strongest feature.
    order = sorted(
        range(len(points)),
        key=lambda j: (
            fields[candidates[j][1]].px,
            -candidates[j][4],
        ),
    )

    for i in order:
        if i in used:
            continue

        point, idx, diameter, aspect, snr = candidates[i]
        group = [i]
        views = {idx}

        neighboring = tree.query_ball_point(
            point, max(20.0, 0.35 * diameter)
        )

        neighboring.sort(
            key=lambda j: np.linalg.norm(point - points[j])
        )

        for j in neighboring:
            other_point, other, dia, ratio, strength = candidates[j]

            if j in used or other in views:
                continue

            if max(dia, diameter) > 2.4 * min(dia, diameter):
                continue

            if (aspect > 2.0) != (ratio > 2.0):
                continue

            group.append(j)
            views.add(other)

        used.update(group)

        # A single high-confidence image is sufficient. A weaker
        # approximately four-sigma seed needs independent confirmation.
        if len(group) == 1 and snr < 4.65:
            continue

        weights = np.array([
            min(15.0, candidates[j][4])
            / fields[candidates[j][1]].px**2
            for j in group
        ])

        combined = np.average(
            points[group], axis=0, weights=weights
        )

        if len(group) > 1:
            if diag.get("split") and {0, 1}.issubset(views):
                split_hits += 1

            differences = [
                float(np.linalg.norm(point - points[j]))
                for j in group[1:]
                if (
                    np.linalg.norm(
                        fields[idx].pos
                        - fields[candidates[j][1]].pos
                    ) > 0.25 * fields[idx].width
                    and fields[idx].survey
                    and fields[candidates[j][1]].survey
                )
            ]

            if differences:
                matches.append(min(differences))

            # Use the best available resolution for physical morphology.
            fine = [
                j for j in group
                if fields[candidates[j][1]].px
                <= 1.15 * fields[idx].px
            ]

            diameter, aspect = np.median(
                [candidates[j][2:4] for j in fine],
                axis=0,
            )

        if (
            np.max(np.abs(combined - origin)) <= _HALF_ROI
            and sizes[0] <= diameter <= sizes[1]
            and aspects[0] <= aspect <= aspects[1]
        ):
            output.append(combined.tolist())

    diag["overlap_pairs"] = len(matches)
    diag["split_pairs"] = split_hits

    if matches:
        diag["overlap_residual_nm"] = float(np.median(matches))

    return sorted(output)


def run(microscope, **params) -> dict:
    start = time.monotonic()

    sizes = tuple(map(float, params["size_nm"]))
    aspects = tuple(map(float, params["aspect"]))

    for low, high in (sizes, aspects):
        if not (0.0 <= low <= high < math.inf and high > 0.0):
            raise ValueError("Invalid particle size or aspect interval")

    if aspects[1] <= 1.0:
        aspects = (
            1.0 / aspects[1],
            1.0 / max(aspects[0], 1e-9),
        )

    stage = microscope.specimen.stage
    optics = microscope.optics

    def read_position():
        position = stage.position
        return np.array(
            [position.x, position.y], dtype=float
        ) * 1e9

    origin = read_position()
    initial_intensity = float(optics.intensity)

    # Metadata supplies a provisional transform immediately. Calibration
    # can improve it, but cannot erase the ability to report detections.
    matrix = np.eye(2, dtype=float)

    moved = False
    pilot = {}
    tiles = []
    costs = []

    diag = {
        "anchor_nm": origin.tolist(),
        "frames": 0,
        "illumination": [],
        "tiles": [],
        "errors": [],
        "restore_errors": [],
        "calibration": "metadata",
        "coverage": 0.0,
        "pilot_verified": False,
    }

    def remaining():
        return _BUDGET - (time.monotonic() - start)

    def move(target):
        nonlocal moved

        moved = True

        stage.absolute_move(StagePosition(
            x=float(target[0] * 1e-9),
            y=float(target[1] * 1e-9),
        ))

    def acquire(n, seconds, fraction=1.0, probe=False):
        """Acquire an unsaturated image with measured illuminated coverage."""
        for attempt in range(4):
            seconds = float(np.clip(seconds, 0.001, 2.0))

            reserve = (
                (1.4 if n == 512 else 3.2)
                + seconds
                + len(tiles) * 0.38
            )

            if remaining() < reserve:
                raise TimeoutError(
                    "Reserved time for analysis and restoration"
                )

            before = time.monotonic()

            try:
                camera = microscope.acquisition.acquire_camera_image(
                    CameraType.BM_CETA,
                    int(n),
                    seconds,
                )
            except Exception as exc:
                if seconds <= 0.5:
                    raise

                diag["exposure_warning"] = str(exc)
                seconds = 0.5
                continue

            diag["frames"] += 1

            if n == 1024:
                costs.append(time.monotonic() - before)

            raw = np.asarray(camera.data)

            px = float(
                camera.metadata.binary_result.pixel_size.x
            ) * 1e9

            if raw.shape != (n, n) or not 0.0 < px < math.inf:
                raise ValueError("Invalid detector geometry")

            image = raw.astype(np.float32)

            if not np.isfinite(image).all():
                raise ValueError("Invalid detector counts")

            limit = 239000.0

            if np.issubdtype(raw.dtype, np.integer):
                limit = min(
                    limit, float(np.iinfo(raw.dtype).max)
                )

            peak = float(image.max())

            plateau = (
                peak > 100.0
                and float(np.mean(image == peak)) > 0.01
            )

            if peak >= 0.99 * limit or plateau:
                diag["saturation_retries"] = (
                    diag.get("saturation_retries", 0) + 1
                )

                seconds *= min(
                    0.5,
                    0.65 * limit / max(peak, 1.0),
                )
                continue

            width = _interior(image)

            if probe:
                diag["illumination"].append({
                    "intensity": float(optics.intensity),
                    "usable_fraction": float(width / n),
                    "peak": peak,
                    "exposure_s": seconds,
                    "median": float(np.median(image)),
                })

            if width == 0:
                return None

            if not probe and width < round(fraction * n):
                return None

            size = width if probe else round(fraction * n)
            border = (n - size) // 2

            image = image[
                border:border+size,
                border:border+size,
            ]

            level = float(np.median(image))

            if level <= 1.0:
                return None

            return SimpleNamespace(
                image=image / level - 1.0,
                px=px,
                width=float(size * px),
                pos=read_position(),
                exposure=seconds,
                level=level,
                limit=limit,
                fraction=float(size / n),
                survey=(n == 1024),
                features=np.empty((0, 5), dtype=float),
            )

        return None

    def spread():
        """Keep the first fully spread setting without condensing again."""
        best = None
        setting = None
        tried = set()

        for change in (0.12, 0.19, 0.27, -0.15, -0.25, 0.0):
            candidate = float(np.clip(
                initial_intensity + change,
                0.005,
                0.995,
            ))

            if candidate in tried:
                continue

            tried.add(candidate)
            optics.intensity = candidate

            field = acquire(512, 0.03, probe=True)

            if field is None:
                continue

            if best is None or field.width > best.width:
                best = field
                setting = float(optics.intensity)

            if field.fraction == 1.0:
                break

        if best is None:
            raise ValueError(
                "No illuminated interior after spread sweep"
            )

        if float(optics.intensity) != setting:
            optics.intensity = setting

        diag.update(
            survey_intensity=setting,
            usable_fraction=float(best.fraction),
            field_nm=float(best.width),
        )

        return best

    def dose(field, n):
        """Predict exposure from measured background counts and binning."""
        previous_n = 1024 if field.survey else 512
        scale = (n / previous_n)**2

        target = (
            0.40 * field.limit
            * field.exposure
            * scale
            / field.level
        )

        return float(np.clip(
            target,
            0.001,
            1.6 if n == 1024 else 0.45,
        ))

    def capture_field(n, seconds, probe):
        """Re-establish illumination if a field loses usable coverage."""
        field = acquire(n, seconds, probe.fraction)

        if field is None:
            replacement = spread()

            field = acquire(
                n,
                dose(replacement, n),
                probe.fraction,
            )

        if field is None:
            raise ValueError("No usable illumination after retry")

        if abs(field.width / probe.width - 1.0) > 0.01:
            raise ValueError("Camera scale changed during acquisition")

        return field

    def calibrate(probe):
        """Measure texture motion before spending the survey budget."""
        seconds = dose(probe, 512)

        try:
            pilot["base"] = capture_field(
                512, seconds, probe
            )
        except Exception as exc:
            diag["base_warning"] = str(exc)
            pilot["base"] = probe

        for name, offset in (
            ("x", (0.24, 0.0)),
            ("y", (0.0, 0.24)),
            ("return", (0.0, 0.0)),
        ):
            try:
                move(origin + probe.width * np.asarray(offset))

                pilot[name] = capture_field(
                    512, seconds, probe
                )

            except Exception as exc:
                diag["errors"].append(
                    "Pilot " + name + ": " + str(exc)
                )

        fit = _geometry(pilot, diag)

        if (
            (fit is None or not diag["pilot_verified"])
            and remaining() > 36.0
        ):
            # A different direction and longer baseline distinguish a
            # real gain discrepancy from a chance correlation maximum.
            diag["first_motion"] = diag.get("motion", [])

            try:
                move(
                    origin
                    - probe.width * np.array([0.28, 0.22])
                )

                pilot["retry"] = capture_field(
                    512,
                    min(0.65, 1.5 * seconds),
                    probe,
                )

                retry_fit = _geometry(pilot, diag)

                if retry_fit is not None:
                    fit = retry_fit
                elif fit is not None:
                    diag["pilot_verified"] = False

            except Exception as exc:
                diag["retry_warning"] = str(exc)

        return fit

    def survey(probe):
        """Acquire overlapping high-resolution fields in camera geometry."""
        inverse = np.linalg.inv(matrix)
        width = float(probe.width)

        grid = np.linspace(-_HALF_ROI, _HALF_ROI, 81)

        roi = np.stack(
            np.meshgrid(grid, grid), axis=-1
        ).reshape(-1, 2) @ matrix.T

        covered = np.zeros(len(roi), dtype=bool)
        stride = 0.82 * width

        def footprint(center):
            return (
                np.max(np.abs(roi - center), axis=1)
                < 0.475 * width
            )

        # A central observation and continuous perimeter traversal avoid
        # long stage jumps between opposite survey corners.
        path = (
            (0, 0),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
        )

        goals = [
            stride * np.asarray(point, dtype=float)
            for point in path
        ]

        planned = np.logical_or.reduce([
            footprint(goal) for goal in goals
        ])

        # Arbitrary rotation or a reduced illuminated interior may leave
        # corners outside the central 3x3 lattice.
        while not planned.all() and len(goals) < 25:
            gaps = roi[~planned]

            anchor = gaps[
                np.argmax(np.max(np.abs(gaps), axis=1))
            ]

            close = gaps[
                np.max(np.abs(gaps - anchor), axis=1)
                < 0.85 * width
            ]

            center = (
                close.min(axis=0) + close.max(axis=0)
            ) * 0.5

            goals.append(center)
            planned |= footprint(center)

        seconds = dose(probe, 1024)
        ceiling = 1.6

        diag.update(
            planned_tiles=int(len(goals)),
            stride_nm=float(stride),
            planned_overlap=0.18,
            survey_resolution=1024,
            survey_exposure_s=float(seconds),
            pixel_size_nm=float(probe.px / 2.0),
        )

        for i, goal in enumerate(goals):
            if covered.all():
                break

            if not np.any(footprint(goal) & ~covered):
                continue

            estimate = (
                max(1.8, float(np.median(costs[-3:])))
                if costs else 2.4
            )

            if remaining() < estimate + 0.38 * len(tiles) + 1.8:
                diag["budget_limited"] = True
                break

            try:
                target = origin + inverse @ goal

                if (
                    np.linalg.norm(read_position() - target)
                    > 0.02 * width
                ):
                    move(target)

                # Split only the central survey exposure. Its two
                # observations independently test weak-particle recurrence.
                split = bool(
                    i == 0
                    and remaining()
                    > (len(goals) + 1) * (estimate + 0.55) + 3.0
                )

                requested = seconds * (0.5 if split else 1.0)

                field = capture_field(
                    1024, requested, probe
                )

                tiles.append(field)

                actual_center = matrix @ (field.pos - origin)
                covered |= footprint(actual_center)

                diag["coverage"] = float(covered.mean())

                # Carry a measured exposure ceiling forward after any
                # saturation retry instead of repeatedly clipping tiles.
                if field.exposure < requested - 1e-6:
                    ceiling = min(ceiling, field.exposure)

                seconds = min(ceiling, dose(field, 1024))

                if split:
                    repeated = capture_field(
                        1024, field.exposure, probe
                    )

                    tiles.append(repeated)
                    diag["split"] = True

                    if repeated.exposure < field.exposure - 1e-6:
                        ceiling = min(
                            ceiling, repeated.exposure
                        )
                        seconds = min(seconds, ceiling)

            except TimeoutError:
                diag["budget_limited"] = True
                break

            except Exception as exc:
                diag["errors"].append(
                    "Survey field " + str(i) + ": " + str(exc)
                )

    try:
        probe = spread()

        try:
            fit = calibrate(probe)

            if fit is not None:
                matrix = fit
                diag["calibration"] = "texture"
            else:
                diag["calibration"] = "metadata"
                diag["pilot_verified"] = False

        except Exception as exc:
            diag["errors"].append(
                "Texture calibration: " + str(exc)
            )

            diag["pilot_verified"] = False

        diag["calibration_seconds"] = round(
            time.monotonic() - start, 3
        )

        # Survey proceeds regardless of particle recurrence, correlation
        # confidence or the availability of a fitted transform.
        survey(probe)

    except Exception as exc:
        diag["errors"].append(str(exc))

    finally:
        # Restore instrument state before offline image processing.
        if moved:
            try:
                move(origin)

                diag["return_error_nm"] = float(
                    np.linalg.norm(read_position() - origin)
                )

            except Exception as exc:
                diag["restore_errors"].append(
                    "Stage: " + str(exc)
                )

        try:
            optics.intensity = initial_intensity

        except Exception as exc:
            diag["restore_errors"].append(
                "Intensity: " + str(exc)
            )

    fields = []

    # Estimate separate detector patterns for each sampling resolution.
    # A failed calibration never suppresses analysis of acquired fields.
    for group in (tiles, list(pilot.values())):
        if not group:
            continue

        try:
            flat, fraction = _flat(group)

        except Exception as exc:
            flat = 0.0
            fraction = 0.0

            diag["errors"].append(
                "Detector-pattern estimate: " + str(exc)
            )

        if group is tiles:
            diag["survey_common_fraction"] = float(fraction)

        for field in group:
            try:
                field.features = _detect(
                    field.image - flat,
                    field.px,
                    sizes[0],
                )

                fields.append(field)

                if field.survey:
                    diag["tiles"].append({
                        "position_nm": field.pos.tolist(),
                        "pixel_nm": float(field.px),
                        "exposure_s": float(field.exposure),
                        "median_counts": float(field.level),
                        "features": int(len(field.features)),
                        "usable_fraction": float(field.fraction),
                    })

            except Exception as exc:
                diag["errors"].append(
                    "Particle analysis: " + str(exc)
                )

    if (
        len(fields) < 2
        or len(tiles) < 2
        or fields[0] is not tiles[0]
        or fields[1] is not tiles[1]
    ):
        diag["split"] = False

    positions = _merge(
        fields,
        matrix,
        origin,
        sizes,
        aspects,
        diag,
    )

    diag.update(
        stage_to_camera=matrix.tolist(),
        camera_to_stage=np.linalg.inv(matrix).tolist(),
        fields=int(len(fields)),
        survey_fields=int(len(tiles)),
        detections=int(len(positions)),
        elapsed_s=round(time.monotonic() - start, 3),
    )

    reasons = []

    if diag["calibration"] != "texture":
        reasons.append("Provisional metadata coordinates")
    elif not diag["pilot_verified"]:
        reasons.append("Incomplete independent motion verification")

    if diag["coverage"] < 0.97:
        reasons.append("Incomplete survey coverage")

    if diag.get("overlap_pairs", 0) < 2:
        reasons.append("Insufficient independent overlap evidence")
    elif diag.get("overlap_residual_nm", math.inf) >= 10.0:
        reasons.append("Large overlap residual")

    if diag.get("split") and diag.get("split_pairs", 0) == 0:
        reasons.append("No split-exposure recurrence")

    if diag["errors"]:
        reasons.append("One or more measurements failed")

    if diag["restore_errors"]:
        reasons.append("Instrument restoration was incomplete")

    if reasons:
        diag["reason"] = ". ".join(reasons)

    return {
        "positions_nm": positions,
        "reliable": bool(not reasons),
        "diagnostics": diag,
    }
