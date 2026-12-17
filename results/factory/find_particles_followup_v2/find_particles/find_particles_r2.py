"""TEM particle survey with measured illumination and stage registration.

All spatial coordinates are in nanometres. The survey covers a 6 um
square centered on the initial stage readout.

Calibration uses independent axis translations, a withheld diagonal
translation, and mutual particle correspondences. An unverified
coordinate transform never produces specimen-coordinate predictions.

Synthetic checks covered rotated and reflected cameras, shot noise,
stationary images, incorrect scale, clipping and diagonal closure.

Not checked: execution against the development microscope and scorer.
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
        "Locate size- and aspect-selected nanoparticles using calibrated "
        "illumination, multiscale detection, verified stage-to-camera "
        "registration and overlapping TEM survey fields."
    ),
    "parameters": {},
}


_HALF_ROI = 3000.0
_STRUCTURE = np.ones((3, 3), dtype=bool)


class _Incomplete(Exception):
    """A required physical measurement could not be verified."""


def _quality(image):
    """Measure illuminated fraction and all four detector corners."""
    n = len(image)
    k = n // 32
    cells = image.reshape(32, k, 32, k).mean(axis=(1, 3))

    center = float(np.median(cells[12:20, 12:20]))
    reference = max(
        1.0,
        center,
        float(np.percentile(cells, 80)),
    )

    corners = float(cells[::31, ::31].min() / reference)
    lit = float(np.mean(image > 0.42 * reference))

    good = center > 1.0 and corners >= 0.60 and lit >= 0.985

    return good, lit, corners


def _standardize(values):
    """Estimate filtered-image noise from its central distribution."""
    low, middle, high = np.percentile(
        values[::3, ::3], (16, 50, 84)
    )
    sigma = max(0.5 * float(high - low), 1e-6)
    return (values - float(middle)) / sigma


def _features(image, px, minimum):
    """Return camera x, y, diameter, aspect ratio and matched-filter SNR."""
    n = len(image)
    k = n // 32

    blocks = image.reshape(32, k, 32, k)
    medians = np.median(blocks, axis=(1, 3))

    background = ndi.zoom(
        ndi.median_filter(medians, size=3),
        k,
        order=1,
        grid_mode=True,
        mode="nearest",
    )

    # Bright-field TEM particles attenuate the transmitted beam.
    contrast = (background - image) / np.maximum(background, 1.0)

    target = float(np.clip(
        minimum / (math.sqrt(8.0) * px),
        0.75,
        5.0,
    ))

    fine = ndi.gaussian_filter(contrast, 0.65)
    z = _standardize(fine)
    score = z.copy()

    # Estimate the noise independently at each integration scale.
    scales = (
        max(1.15, 0.65 * target),
        max(1.90, target),
        max(3.00, 1.55 * target),
    )

    for sigma in scales:
        smooth = ndi.gaussian_filter(
            contrast, sigma, truncate=3.0
        )
        np.maximum(score, _standardize(smooth), out=score)

    support = (z > 2.9) | ((score > 4.6) & (z > 1.0))
    labels, count = ndi.label(support, _STRUCTURE)

    if not count:
        return np.empty((0, 5), dtype=float)

    # Require an actual local maximum. This prevents the broad response
    # of a strong particle from promoting adjacent noise components.
    seeds = (
        (score >= 5.2)
        & (score == ndi.maximum_filter(score, size=5))
    )
    ids = np.unique(labels[seeds])
    boxes = ndi.find_objects(labels)
    rows = []

    for index in ids[ids > 0] - 1:
        bounds = boxes[index]
        if bounds is None:
            continue

        ys, xs = bounds

        if min(
            xs.start, ys.start, n - xs.stop, n - ys.stop
        ) < 3:
            continue

        y0 = ys.start - 2
        x0 = xs.start - 2
        area = np.s_[y0:ys.stop + 2, x0:xs.stop + 2]

        component = labels[area] == index + 1
        value = z[area]
        height = float(np.percentile(value[component], 95))

        if height < 2.6:
            continue

        # Measure fractional occupancy around half contrast. A fixed
        # per-pixel significance threshold would shrink faint particles.
        region = ndi.binary_dilation(component, iterations=2)
        weights = region * np.clip(
            (value / height - 0.25) * 2.0, 0.0, 1.0
        )
        mass = float(weights.sum())

        if mass < 1.2:
            continue

        y, x = np.nonzero(weights)
        w = weights[y, x].astype(float)
        points = np.column_stack((x, y))

        center = np.average(points, axis=0, weights=w)
        delta = points - center
        covariance = (delta.T * w) @ delta / mass

        # Include the second moment of an individual detector pixel.
        minor, major = np.linalg.eigvalsh(covariance) + 1.0 / 12.0
        ratio = math.sqrt(major / minor)

        # Compensate for the small smoothing kernel in the half-height
        # area, retaining sub-resolution objects supported by the filter.
        diameter = math.sqrt(
            max(1.0, 4.0 * mass / math.pi - 1.6)
        ) * px

        if ratio <= 2.0:
            # A projected sphere has half-height diameter sqrt(3)/2
            # times its physical diameter.
            diameter *= 1.0 + 0.15 * float(np.clip(
                diameter / px - 2.0, 0.0, 1.0
            ))
        else:
            # Retain the volume-equivalent diameter convention for rods.
            width = math.sqrt(12.0 * minor)
            length = math.sqrt(12.0 * major)
            diameter = (1.5 * width**2 * length)**(1.0 / 3.0) * px

        xy = (
            center + [x0, y0] - (n - 1) / 2.0
        ) * px

        rows.append((
            float(xy[0]),
            float(xy[1]),
            float(diameter),
            float(ratio),
            float(score[area][component].max()),
        ))

    return np.asarray(rows, dtype=float).reshape(-1, 5)


def _texture(image):
    """Bin to 256 pixels and isolate specimen texture without whitening."""
    k = len(image) // 256
    coarse = image.reshape(256, k, 256, k).mean(axis=(1, 3))

    band = (
        ndi.gaussian_filter(coarse, 0.6)
        - ndi.gaussian_filter(coarse, 3.0)
    )

    return np.clip(_standardize(band), -14.0, 14.0)


def _correlation(first, second, travel, width):
    """Find the nonperiodic normalized correlation peak in any direction.

    The returned displacement maps second-frame camera coordinates
    into first-frame camera coordinates.
    """
    n = len(first)
    unit = width / n

    def correlate(a, b):
        return fftconvolve(a, b[::-1, ::-1], mode="full")

    ones = np.ones_like(first)
    energy = (
        correlate(first * first, ones)
        * correlate(ones, second * second)
    )

    cc = correlate(first, second) / np.sqrt(
        np.maximum(energy, 1e-8)
    )

    coords = np.arange(1 - n, n)
    distance = np.hypot(
        coords[:, None], coords[None, :]
    ) * unit

    # Use the measured travel as a radial constraint. No camera-axis
    # orientation or handedness is assumed.
    valid = np.abs(distance - travel) < (
        0.14 * travel + 2.0 * unit
    )

    if not np.any(valid):
        return None

    y, x = np.unravel_index(
        np.argmax(np.where(valid, cc, -np.inf)),
        cc.shape,
    )

    if min(x, y, cc.shape[0] - y - 1, cc.shape[1] - x - 1) < 1:
        return None

    def offset(left, middle, right):
        denominator = max(
            float(2.0 * middle - left - right), 1e-8
        )
        return float(np.clip(
            0.5 * float(right - left) / denominator,
            -0.5,
            0.5,
        ))

    peak = cc[y, x]
    shift = np.array([
        coords[x] + offset(cc[y, x - 1], peak, cc[y, x + 1]),
        coords[y] + offset(cc[y - 1, x], peak, cc[y + 1, x]),
    ])

    return shift * unit, float(peak)


def _matches(first, second, shift, radius, width):
    """Refine a translation and measure mutual overlap recurrence."""
    x = first[:, :2]
    y = second[:, :2]

    if min(len(x), len(y)) == 0:
        return None

    shift = np.asarray(shift, dtype=float).copy()
    tree = cKDTree(x)

    for scale in (1.0, 0.65, 0.55):
        moved = y + shift
        distance, index = tree.query(moved)
        reverse = cKDTree(moved).query(x)[1]

        valid = (
            (distance < scale * radius)
            & (reverse[index] == np.arange(len(y)))
        )

        if not valid.any():
            return None

        differences = x[index[valid]] - y[valid]
        shift = np.median(differences, axis=0)

    limit = width / 2.0 - radius

    def visible(points, displacement):
        return np.all(
            (np.abs(points) < limit)
            & (np.abs(points + displacement) < limit),
            axis=1,
        )

    left = visible(x, -shift)
    right = visible(y, shift)

    hits = int(np.sum(valid & left[index] & right))
    rate = 2.0 * hits / max(
        1, int(left.sum() + right.sum())
    )

    residual = float(np.median(
        np.linalg.norm(differences - shift, axis=1)
    ))

    return shift, hits, float(rate), residual


def _fit(moves, shifts, px, check):
    """Fit two axes, test a withheld diagonal, then combine all moves."""
    moves = np.asarray(moves, dtype=float)
    shifts = np.asarray(shifts, dtype=float)

    independence = abs(float(np.linalg.det(moves[:2])))
    baseline = float(np.prod(
        np.linalg.norm(moves[:2], axis=1)
    ))

    if baseline <= 0.0 or independence < 0.8 * baseline:
        return None

    matrix = np.linalg.solve(moves[:2], shifts[:2]).T

    error = float(
        np.linalg.norm(matrix @ moves[2] - shifts[2]) / px
    )
    check["closure_px"] = error

    if error > 3.0:
        return None

    combined = np.linalg.lstsq(
        moves, shifts, rcond=None
    )[0].T

    for candidate in (matrix, combined):
        gains = np.linalg.norm(candidate, axis=0)
        cosine = float(
            candidate[:, 0] @ candidate[:, 1]
            / max(float(np.prod(gains)), 1e-12)
        )

        check.update(
            gains=gains.tolist(),
            axis_cosine=cosine,
        )

        if (
            np.max(np.abs(gains - 1.0)) > 0.08
            or abs(cosine) > math.sin(math.radians(5.0))
        ):
            return None

    return combined


def _register(previous, field, matrix):
    """Refine a tile center using mutual matches and displacement votes."""
    expected = matrix @ (field.position - previous.position)
    width = min(previous.width, field.width)
    px = max(previous.px, field.px)

    first = previous.features
    second = field.features

    if (
        np.max(np.abs(expected)) > 0.96 * width
        or not len(first)
        or not len(second)
    ):
        return None

    def test(guess):
        match = _matches(
            first, second, guess, 4.0 * px, width
        )

        if match is None:
            return None

        shift, hits, rate, residual = match

        if (
            hits >= 3
            and rate >= 0.50
            and residual < 1.6 * px
            and np.linalg.norm(shift - expected) < 0.04 * width
        ):
            return previous.center + shift, hits, rate

        return None

    direct = test(expected)

    if direct is not None:
        return direct

    # Search for a coherent displacement correction when the readout
    # prediction alone does not recover the shared particles.
    x = first[np.argsort(-first[:, 4])[:300], :2]
    y = second[np.argsort(-second[:, 4])[:300], :2]

    delta = (
        x[:, None, :] - y[None, :, :]
    ).reshape(-1, 2) - expected

    delta = delta[
        np.max(np.abs(delta), axis=1) < 0.04 * width
    ]

    if len(delta) < 3:
        return None

    groups = cKDTree(delta).query_ball_point(delta, 2.0 * px)
    group = max(groups, key=len)

    if len(group) >= 3:
        return test(expected + np.median(delta[group], axis=0))

    return None


def _merge(fields, matrix, origin, sizes, aspects):
    """Transform detections to specimen coordinates and merge repeats."""
    inverse = np.linalg.inv(matrix)

    low_aspect, high_aspect = aspects

    if high_aspect <= 1.0:
        low_aspect, high_aspect = (
            1.0 / high_aspect,
            1.0 / max(low_aspect, 1e-9),
        )

    items = []

    for field_id, field in enumerate(fields):
        # field.center and feature offsets are both camera-frame
        # distances. The full inverse preserves measured response gains.
        coordinates = (
            field.center + field.features[:, :2]
        ) @ inverse.T

        for point, feature in zip(coordinates, field.features):
            diameter, ratio, snr = feature[2:]

            if (
                np.max(np.abs(point)) <= _HALF_ROI
                and sizes[0] <= diameter <= sizes[1]
                and low_aspect <= ratio <= high_aspect
            ):
                items.append((
                    origin + point,
                    float(diameter),
                    float(snr),
                    float(field.px),
                    field_id,
                ))

    if not items:
        return []

    points = np.asarray([item[0] for item in items])
    tree = cKDTree(points)
    used = set()
    output = []

    order = sorted(
        range(len(items)),
        key=lambda i: (items[i][3], -items[i][2]),
    )

    for i in order:
        if i in used:
            continue

        point, diameter, _, px, tile = items[i]
        group = [i]
        seen = {tile}

        candidates = tree.query_ball_point(
            point, max(2.0 * px, 0.35 * diameter)
        )
        candidates.sort(
            key=lambda j: np.linalg.norm(points[j] - point)
        )

        for j in candidates:
            other_point, other_diameter, _, other_px, other_tile = items[j]

            if j in used or other_tile in seen:
                continue

            tolerance = max(
                2.0 * min(px, other_px),
                0.35 * min(diameter, other_diameter),
            )

            if np.linalg.norm(other_point - point) <= tolerance:
                group.append(j)
                seen.add(other_tile)

        used.update(group)

        weights = [
            min(30.0, items[j][2]) / items[j][3]**2
            for j in group
        ]

        output.append(
            np.average(
                points[group], axis=0, weights=weights
            ).tolist()
        )

    return sorted(output)


def run(microscope, **params) -> dict:
    start = time.monotonic()

    sizes = tuple(map(float, params["size_nm"]))
    aspects = tuple(map(float, params["aspect"]))

    for low, high in (sizes, aspects):
        if not (0.0 <= low <= high < math.inf and high > 0.0):
            raise ValueError("Invalid particle size or aspect interval")

    stage = microscope.specimen.stage
    optics = microscope.optics

    def read_position():
        position = stage.position
        return np.array(
            [position.x, position.y], dtype=float
        ) * 1e9

    origin = read_position()
    initial_intensity = float(optics.intensity)

    moved = False
    changed_mag = False
    mag = None
    original_mag = None

    diag = {
        "frames": 0,
        "anchor_nm": origin.tolist(),
        "illumination": [],
        "calibration": [],
        "tiles": [],
        "coverage": 0.0,
        "errors": [],
        "restore_errors": [],
    }

    matrix = None
    fields = []
    costs = {512: [], 1024: []}

    def remaining():
        return 58.0 - (time.monotonic() - start)

    def overhead(n):
        if costs[n]:
            return float(np.median(costs[n][-4:]))
        return 1.95 if n == 1024 else 0.65

    def move(target):
        nonlocal moved

        moved = True
        stage.absolute_move(StagePosition(
            x=float(target[0] * 1e-9),
            y=float(target[1] * 1e-9),
        ))

    def capture(n, seconds, analyze=True):
        """Acquire a measured field with exposure backtracking."""
        seconds = float(seconds)

        for _ in range(5):
            if remaining() < overhead(n) + seconds + 0.3:
                raise _Incomplete("Acquisition time limit")

            before = time.monotonic()

            try:
                acquired = microscope.acquisition.acquire_camera_image(
                    CameraType.BM_CETA,
                    int(n),
                    float(seconds),
                )
            except Exception as exc:
                if seconds <= 0.5:
                    raise _Incomplete(str(exc)) from exc

                diag["exposure_warning"] = str(exc)
                seconds = 0.5
                continue

            diag["frames"] += 1

            raw = np.asarray(acquired.data)
            px = float(
                acquired.metadata.binary_result.pixel_size.x
            ) * 1e9

            if raw.shape != (n, n) or not 0.0 < px < math.inf:
                raise _Incomplete("Invalid detector geometry")

            image = np.asarray(raw, dtype=np.float32)

            if not np.isfinite(image).all():
                raise _Incomplete("Invalid detector counts")

            # Use the observed camera headroom and respect narrower
            # integer detector representations.
            limit = 239000.0

            if np.issubdtype(raw.dtype, np.integer):
                limit = min(
                    limit, float(np.iinfo(raw.dtype).max)
                )

            level = float(np.median(image))
            peak = float(image.max())
            clipped = float(np.mean(image >= 0.99 * limit))

            plateau = (
                peak > 100.0
                and peak > level
                and float(np.mean(image == peak)) > 0.01
            )

            if clipped > 0.0 or plateau:
                diag["saturation_retries"] = (
                    diag.get("saturation_retries", 0) + 1
                )

                seconds *= min(
                    0.5, 0.65 * limit / max(peak, 1.0)
                )
                seconds = max(0.001, seconds)
                continue

            ok, lit, corners = _quality(image)

            if not analyze:
                diag["illumination"].append({
                    "intensity": float(optics.intensity),
                    "exposure_s": float(seconds),
                    "median": level,
                    "lit": lit,
                    "corners": corners,
                    "peak": peak,
                })

            field = SimpleNamespace(
                position=read_position(),
                n=n,
                px=px,
                width=float(n * px),
                exposure=float(seconds),
                level=level,
                limit=limit,
                ok=ok,
                lit=lit,
                corners=corners,
                features=np.empty((0, 5), dtype=float),
                texture=None,
                center=None,
            )

            # No registration or particle measurement is performed
            # on a field containing a stationary beam boundary.
            if analyze and ok:
                field.features = _features(
                    image, px, sizes[0]
                )
                field.texture = _texture(image)

            costs[n].append(max(
                0.4 if n == 512 else 1.45,
                time.monotonic() - before - seconds,
            ))

            return field

        raise _Incomplete("Persistent detector saturation")

    def illuminate():
        """Spread before the first image and measure the coverage boundary."""
        tried = set()

        for delta in (0.12, 0.19, 0.27, -0.12, -0.22, 0.0):
            setting = float(np.clip(
                initial_intensity + delta, 0.005, 0.995
            ))

            if setting in tried:
                continue

            tried.add(setting)
            optics.intensity = setting
            probe = capture(512, 0.03, analyze=False)

            if not probe.ok:
                continue

            # Approach the delivered setting from a verified full-field
            # setting, retaining the last successful illumination.
            low = initial_intensity
            high = setting

            for _ in range(3):
                if abs(high - low) < 0.01:
                    break

                middle = 0.5 * (low + high)
                optics.intensity = middle

                test = capture(512, 0.03, analyze=False)

                if test.ok:
                    high = middle
                    probe = test
                else:
                    low = middle

            optics.intensity = high
            diag["survey_intensity"] = float(high)

            return probe

        raise _Incomplete(
            "Could not fill detector with unsaturated illumination"
        )

    def pilot():
        """Choose optical sampling only when the survey budget permits."""
        nonlocal mag, original_mag, changed_mag

        probe = illuminate()

        if sizes[0] >= 4.0 * probe.width / 1024:
            return probe

        try:
            mag = optics.magnification
            original_mag = mag.value
            nominal = float(original_mag.nominal)

            if nominal <= 0.0:
                raise ValueError("Invalid initial magnification")

            higher = [
                value for value in mag.available_values
                if float(value.nominal) > nominal
            ]

            if higher:
                choice = min(
                    higher, key=lambda value: float(value.nominal)
                )

                predicted = (
                    probe.width * nominal / float(choice.nominal)
                )

                count = math.ceil(
                    1.0 + max(
                        0.0,
                        2.0 * _HALF_ROI / predicted - 0.95,
                    ) / 0.82
                )**2

                if count * (overhead(1024) + 1.25) + 9.0 < remaining():
                    changed_mag = True
                    mag.value = choice

                    test = capture(512, 0.03, analyze=False)

                    # Confirm that optical magnification actually changed
                    # the field width reported by the camera.
                    if (
                        test.ok
                        and 0.93 * predicted < test.width
                        and test.width < 0.99 * probe.width
                    ):
                        diag["magnification"] = float(choice.nominal)
                        diag["field_before_mag_nm"] = float(probe.width)
                        return test

        except _Incomplete:
            raise
        except Exception as exc:
            diag["magnification_warning"] = str(exc)

        if changed_mag:
            mag.value = original_mag
            changed_mag = False

        return probe

    def calibrate(probe):
        """Measure dose, two camera axes and independent diagonal closure."""
        attempts = (
            ((0.0, 0.0), 0.145),
            ((-0.38, 0.32), -0.19),
            ((0.40, -0.33), 0.22),
        )

        for attempt, (offset, step) in enumerate(attempts):
            n = 512 if attempt == 0 else 1024

            target = (
                0.44 * probe.limit * probe.exposure
                / max(probe.level, 1.0)
                * (n / 512.0)**2
            )

            seconds = min(
                target, (0.45, 1.15, 1.65)[attempt]
            )
            seconds = max(0.004, seconds)

            if attempt:
                move(origin + np.asarray(offset) * probe.width)

            check = {
                "resolution": int(n),
                "measurements": [],
            }
            diag["calibration"].append(check)

            # Acquire the higher dose first so any saturation backtracking
            # also establishes the correct exposure for the half-dose test.
            reference = capture(n, seconds)
            low = capture(n, 0.5 * reference.exposure)

            if not low.ok or not reference.ok:
                check["failure"] = "illumination"
                probe = illuminate()
                continue

            if abs(low.width / reference.width - 1.0) > 0.01:
                check["failure"] = "scale changed"
                continue

            pair = _matches(
                low.features,
                reference.features,
                np.zeros(2),
                4.0 * reference.px,
                reference.width,
            )

            response = (
                reference.level * low.exposure
                / max(low.level * reference.exposure, 1e-9)
            )

            count_ratio = (
                len(low.features) / max(1, len(reference.features))
            )

            check.update(
                dose_response=float(response),
                exposures_s=[
                    float(low.exposure),
                    float(reference.exposure),
                ],
                counts=[
                    int(len(low.features)),
                    int(len(reference.features)),
                ],
                recurrence=float(pair[2]) if pair else 0.0,
            )

            if (
                not 0.8 < response < 1.2
                or reference.exposure < 1.5 * low.exposure
                or not 0.65 <= count_ratio <= 1.35
                or pair is None
                or pair[1] < 8
                or pair[2] < 0.50
                or np.linalg.norm(pair[0]) > 3.0 * reference.px
            ):
                check["failure"] = "dose or feature recurrence"
                continue

            moves = []
            shifts = []
            frames = [reference]

            for direction in ((1, 0), (0, 1), (1, 1)):
                target_position = (
                    reference.position
                    + step * reference.width * np.asarray(direction)
                )

                move(target_position)
                field = capture(n, reference.exposure)

                delta = field.position - reference.position
                travel = float(np.linalg.norm(delta))

                if (
                    not field.ok
                    or abs(field.width / reference.width - 1.0) > 0.01
                    or not 0.07 * reference.width < travel
                    or travel >= 0.4 * reference.width
                ):
                    break

                correlation = _correlation(
                    reference.texture,
                    field.texture,
                    travel,
                    reference.width,
                )

                if correlation is None:
                    break

                shift, coefficient = correlation

                report = {
                    "move_nm": delta.tolist(),
                    "correlation": float(coefficient),
                    "peak_nm": shift.tolist(),
                }
                check["measurements"].append(report)

                match = _matches(
                    reference.features,
                    field.features,
                    shift,
                    4.0 * reference.px,
                    reference.width,
                )

                if match is None:
                    break

                refined, hits, rate, residual = match
                gain = float(np.linalg.norm(refined) / travel)

                report.update(
                    shift_nm=refined.tolist(),
                    hits=int(hits),
                    repeat=float(rate),
                    gain=gain,
                    residual_nm=float(residual),
                )

                if (
                    coefficient < 0.02
                    or hits < 8
                    or rate < 0.50
                    or not 0.92 <= gain <= 1.08
                    or residual > 1.5 * reference.px
                    or np.linalg.norm(refined - shift)
                    > 3.0 * reference.px
                ):
                    break

                moves.append(delta)
                shifts.append(refined)
                frames.append(field)

            if len(moves) == 3:
                fitted = _fit(
                    moves, shifts, reference.px, check
                )

                if fitted is not None:
                    check["verified"] = True
                    diag["pilot_verified"] = True
                    return fitted, frames

            check["failure"] = "unverified motion"

        raise _Incomplete(
            "No independently verified stage transform"
        )

    def survey(references):
        """Cover the transformed specimen square with overlapping fields."""
        reference = references[0]
        width = reference.width
        inverse = np.linalg.inv(matrix)

        for field in references:
            field.center = matrix @ (field.position - origin)

        grid = np.linspace(-_HALF_ROI, _HALF_ROI, 81)
        roi = np.stack(
            np.meshgrid(grid, grid), axis=-1
        ).reshape(-1, 2) @ matrix.T

        half = 0.478 * width
        stride = 0.82 * width

        def footprint(center):
            return np.max(
                np.abs(roi - center), axis=1
            ) < half

        covered = np.zeros(len(roi), dtype=bool)

        # Reuse calibration observations at survey resolution.
        if reference.n == 1024:
            fields.extend(references)

            for field in references:
                covered |= footprint(field.center)

        planned = covered.copy()
        pending = []

        # Build the central lattice before adding fields needed only
        # for the rotated corners of the specimen square.
        for y in (0, -1, 1):
            for x in (0, -1, 1):
                goal = stride * np.array([x, y], dtype=float)
                mask = footprint(goal)

                if np.any(mask & ~planned):
                    pending.append((goal, mask))
                    planned |= mask

        while not planned.all() and len(pending) < 32:
            gaps = roi[~planned]
            far = gaps[np.argmax(np.max(np.abs(gaps), axis=1))]

            nearby = gaps[
                np.max(np.abs(gaps - far), axis=1)
                < 0.9 * width
            ]

            goal = 0.5 * (
                nearby.min(axis=0) + nearby.max(axis=0)
            )

            mask = footprint(goal)
            planned |= mask
            pending.append((goal, mask))

        diag.update(
            planned_tiles=int(len(pending)),
            stride_nm=float(stride),
            planned_overlap=0.18,
        )

        n = 1024

        if (
            reference.n == 512
            and (
                len(pending) * (overhead(n) + 0.8) > remaining()
                or sizes[0] >= 5.0 * width / 512.0
            )
        ):
            n = 512
            fields.extend(references)

            for field in references:
                covered |= footprint(field.center)

        seconds = (
            0.44 * reference.limit * reference.exposure
            / max(reference.level, 1.0)
            * (n / reference.n)**2
        )

        seconds = min(seconds, 1.6 if n == 1024 else 0.6)
        seconds = max(0.004, seconds)

        diag.update(
            survey_resolution=int(n),
            survey_exposure_s=float(seconds),
            pixel_size_nm=float(width / n),
        )

        current = np.zeros(2)
        repeats = []
        unsupported = 0

        while pending:
            pending = [
                (point, mask) for point, mask in pending
                if np.any(mask & ~covered)
            ]

            if not pending:
                break

            allowance = (
                (remaining() - 1.0) / len(pending) - overhead(n)
            )

            dose = min(
                seconds,
                max(0.4 if n == 1024 else 0.1, allowance),
            )

            if remaining() < overhead(n) + dose + 0.5:
                diag["budget_reason"] = "Survey acquisition limit"
                break

            def priority(item):
                point, mask = item
                distance = np.linalg.norm(point - current) / stride
                return (
                    int(np.max(np.abs(point)) > stride),
                    round(float(distance), 1),
                    -int((mask & ~covered).sum()),
                )

            index = min(
                range(len(pending)),
                key=lambda i: priority(pending[i]),
            )
            goal, _ = pending.pop(index)

            move(origin + inverse @ goal)
            field = capture(n, dose)

            if not field.ok:
                illuminate()
                field = capture(n, dose)

            if (
                not field.ok
                or abs(field.width / width - 1.0) > 0.01
            ):
                raise _Incomplete(
                    "Survey illumination or scale changed"
                )

            if field.exposure < dose:
                seconds = field.exposure

            field.center = matrix @ (field.position - origin)

            neighbors = fields if fields else references
            votes = []
            shared = 0

            for previous in neighbors:
                offset = field.center - previous.center

                visible = (
                    np.abs(previous.features[:, :2] - offset)
                    < half
                )

                shared = max(
                    shared,
                    int(np.all(visible, axis=1).sum()),
                )

                result = _register(previous, field, matrix)

                if result is not None:
                    votes.append(result)

            tile = {
                "position_nm": field.position.tolist(),
                "features": int(len(field.features)),
                "exposure_s": float(field.exposure),
                "overlaps": int(len(votes)),
                "lit_fraction": float(field.lit),
                "corner_ratio": float(field.corners),
            }

            if votes:
                centers, hits, rates = zip(*votes)
                centers = np.asarray(centers)

                center = np.average(
                    centers, axis=0, weights=hits
                )

                spread = float(np.max(
                    np.linalg.norm(centers - center, axis=1)
                ))

                tile.update(
                    repeat=float(min(rates)),
                    spread_nm=spread,
                )

                if spread < 3.0 * max(field.px, reference.px):
                    field.center = center
                    repeats.extend(rates)
                else:
                    diag["errors"].append(
                        "Inconsistent tile translations"
                    )

            elif shared >= 5 and fields:
                unsupported += 1
                tile["registration"] = "insufficient overlap recurrence"

            else:
                tile["registration"] = "sparse overlap"

            diag["tiles"].append(tile)
            fields.append(field)

            current = field.center
            covered |= footprint(current)
            diag["coverage"] = float(covered.mean())

        diag.update(
            verified_overlaps=int(len(repeats)),
            unsupported_tiles=int(unsupported),
            coverage=float(covered.mean()),
        )

        if repeats:
            diag["min_recurrence"] = float(min(repeats))
            diag["mean_recurrence"] = float(np.mean(repeats))

        if not repeats:
            diag["reason"] = "No verified survey overlap"
        elif unsupported:
            diag["reason"] = "Missing recurrence in populated tile overlap"
        elif diag["coverage"] < 0.97:
            diag["reason"] = "Incomplete survey coverage"

    try:
        probe = pilot()
        matrix, references = calibrate(probe)

        diag.update(
            stage_to_camera=matrix.tolist(),
            camera_to_stage=np.linalg.inv(matrix).tolist(),
            field_nm=float(references[0].width),
            calibration_seconds=round(time.monotonic() - start, 3),
        )

        survey(references)

    except _Incomplete as exc:
        diag["reason"] = str(exc)

    except Exception as exc:
        diag["reason"] = "Instrument or measurement failure"
        diag["errors"].append(repr(exc))

    finally:
        def restore(function, *args):
            try:
                function(*args)
            except Exception as exc:
                diag["restore_errors"].append(repr(exc))

        if moved:
            restore(move, origin)

            try:
                diag["return_error_nm"] = float(
                    np.linalg.norm(read_position() - origin)
                )
            except Exception as exc:
                diag["restore_errors"].append(repr(exc))

        if changed_mag:
            restore(setattr, mag, "value", original_mag)

        restore(
            setattr, optics, "intensity", initial_intensity
        )

    positions = []

    if matrix is not None and fields:
        positions = _merge(
            fields, matrix, origin, sizes, aspects
        )

    if matrix is None:
        diag.setdefault(
            "reason", "Stage-to-camera calibration unavailable"
        )

    if diag["restore_errors"]:
        diag.setdefault(
            "reason", "Instrument restoration was incomplete"
        )

    if diag["errors"]:
        diag.setdefault(
            "reason", "Survey measurements were inconsistent"
        )

    diag.update(
        fields=int(len(fields)),
        detections=int(len(positions)),
        elapsed_s=round(time.monotonic() - start, 3),
    )

    return {
        "positions_nm": positions,
        "reliable": bool(
            matrix is not None
            and "reason" not in diag
            and diag.get("pilot_verified", False)
            and diag["coverage"] >= 0.97
            and diag.get("verified_overlaps", 0) > 0
        ),
        "diagnostics": diag,
    }
