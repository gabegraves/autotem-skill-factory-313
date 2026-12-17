"""TEM particle survey with measured illumination and stage calibration.

Acquire at the delivered optics first. Retain usable observations even
when optional instrument queries or registration fail. Measure camera
orientation and stage response from specimen motion, then cover the
requested six-micrometre square with overlapping fields.

All distances used internally are nanometres.

Not checked: execution against the development microscope and scorer.
"""

import math
import time
from contextlib import ExitStack

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import irfft2, rfft2
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": (
        "Locate size- and aspect-selected particles using measured "
        "specimen contrast, stage-motion calibration, overlapping TEM "
        "fields and specimen-coordinate deduplication."
    ),
    "parameters": {},
}


class _Incomplete(Exception):
    """A physical measurement could not be verified."""


class _Budget(_Incomplete):
    """The remaining acquisition budget is insufficient."""


_STRUCTURE = np.ones((3, 3), dtype=bool)
_EMPTY = np.empty((0, 6), dtype=float)
_HALF_ROI = 3000.0


def _noise(values):
    values = np.asarray(values, dtype=np.float32)
    low, center, high = np.percentile(values, (16, 50, 84))
    mad = 1.4826 * np.median(np.abs(values - center))
    return float(center), max(
        0.25,
        float(mad),
        float(high - center),
        float(center - low),
    )


def _background(image):
    """Estimate local background and noise without fitting particle peaks."""
    n = len(image)
    k = 32 if n >= 768 else 16
    tiles = n // k

    blocks = image.reshape(tiles, k, tiles, k)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(tiles, tiles, -1)

    low, middle, high = np.percentile(blocks, (16, 50, 84), axis=2)
    mad = 1.4826 * np.median(
        np.abs(blocks - middle[:, :, None]), axis=2
    )
    sigma = np.maximum.reduce((mad, high - middle, middle - low))
    typical = max(0.25, float(np.median(sigma)))
    sigma = np.clip(sigma, 0.55 * typical, 3.0 * typical)

    def interpolate(values):
        values = ndi.median_filter(values, size=3, mode="nearest")
        return ndi.zoom(
            values.astype(np.float32),
            k,
            order=1,
            mode="nearest",
            grid_mode=True,
        )

    return interpolate(middle), interpolate(sigma)


def _interior(image):
    """Find a centered analysis square strictly inside a diffuse beam."""
    n = len(image)
    k = n // 32
    profile = np.median(
        image.reshape(32, k, 32, k), axis=(1, 3)
    ).astype(np.float32)
    profile = ndi.gaussian_filter(profile, 0.65)

    level = float(np.percentile(profile, 80))
    central = float(np.median(profile[12:20, 12:20]))
    pedestal = float(np.median(profile))

    info = {
        "background": pedestal,
        "lit_fraction": None,
        "corner_ratio": None,
        "coverage_mode": "particle_recurrence",
        "clipped": False,
        "crop_fraction": 1.0,
    }

    # A dark detector background can contain bright specimen particles.
    # Its illumination extent must be checked from recurring features.
    if max(level, central) <= 50.0:
        return image, info

    level = max(level, central, 1.0)
    lit = ndi.binary_fill_holes(profile > 0.45 * level)
    corner = min(
        float(np.median(profile[y:y + 3, x:x + 3]))
        for y in (0, 29)
        for x in (0, 29)
    )
    ratio = corner / level
    fraction = float(lit.mean())

    info.update(
        coverage_mode="diffuse_background",
        lit_fraction=fraction,
        corner_ratio=float(ratio),
        clipped=bool(fraction < 0.985 or ratio < 0.60),
    )

    if not info["clipped"]:
        return image, info

    # Leave a full profile tile between the analysis boundary and a
    # measured beam boundary. Keep the crop centered so that its origin
    # remains the physical detector center.
    safe = ndi.binary_erosion(lit, iterations=1, border_value=0)

    for margin in range(1, 13):
        region = safe[margin:32 - margin, margin:32 - margin]
        if region.size and np.all(region):
            inset = margin * k
            size = n - 2 * inset
            size = (size // 32) * 32
            if size < 128:
                break
            inset = (n - size) // 2
            info["crop_fraction"] = float(size / n)
            return image[inset:n - inset, inset:n - inset], info

    info["crop_fraction"] = 0.0
    return None, info


def _contrast(image):
    """Determine particle polarity from signed local contrast."""
    n = len(image)
    binned = image.reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3))
    center, noise = _noise(binned)
    residual = binned - center

    if center > 50.0:
        background, _ = _background(binned)
        residual = binned - background
        center, noise = _noise(residual)
        residual -= center

    low, high = np.percentile(residual, (0.05, 99.95))
    sign = 1 if high >= -low else -1
    tail = max(0.0, float(high if sign > 0 else -low))

    return sign, float(tail / noise), tail


def _features(image, px, lower_size, polarity):
    """Return camera X, Y, minor width, major length, fill and peak SNR."""
    n = len(image)
    background, sigma = _background(image)
    raw = polarity * (image - background) / sigma

    smooth = ndi.gaussian_filter(raw, 0.65)
    center, noise = _noise(smooth[::2, ::2])
    smooth = (smooth - center) / noise

    if np.percentile(smooth[::2, ::2], 99.9) < 8.0:
        scale = float(np.clip(lower_size / (5.0 * px), 0.9, 2.5))
        integrated = ndi.gaussian_filter(raw, scale)
        center, noise = _noise(integrated[::2, ::2])
        integrated = (integrated - center) / noise
        smooth = np.maximum(smooth, integrated)

    labels, count = ndi.label(smooth > 4.5, _STRUCTURE)

    if not count:
        return _EMPTY.copy()

    areas = np.bincount(labels.ravel())
    peaks = ndi.maximum(smooth, labels, np.arange(count + 1))
    valid = (
        (areas >= 4)
        & (areas < 0.02 * n * n)
        & (peaks >= 6.0)
    )
    valid[0] = False

    boxes = ndi.find_objects(labels)
    found = []

    for index in np.flatnonzero(valid):
        bounds = boxes[index - 1]
        if bounds is None:
            continue

        ys, xs = bounds
        if min(xs.start, ys.start) < 4 or max(xs.stop, ys.stop) > n - 4:
            continue

        support = labels[ys, xs] == index
        local_raw = raw[ys, xs]
        local_smooth = smooth[ys, xs]
        peak = float(np.max(local_raw[support]))
        snr = max(float(peaks[index]), peak)

        if peak >= 10.0:
            core_level = float(np.percentile(local_raw[support], 90))
            core = support & (local_raw >= max(3.0, 0.25 * core_level))
        else:
            core = support & (
                local_smooth >= max(4.5, 0.30 * peaks[index])
            )

        if core.sum() < 4:
            core = support & (
                local_smooth >= max(4.5, 0.25 * peaks[index])
            )

        if core.sum() < 4:
            continue

        core = ndi.binary_fill_holes(core)
        rows, cols = np.nonzero(core)
        coords = np.column_stack((cols, rows)).astype(float)
        center = coords.mean(axis=0)
        centered = coords - center

        eig = np.linalg.eigvalsh(
            centered.T @ centered / len(coords)
        )
        width, length = np.sqrt(
            12.0 * np.maximum(eig, 0.0) + 1.0
        )
        fill = float(len(coords) / (width * length))

        if fill < 0.65:
            continue

        weights = np.maximum(local_raw[core], 0.0)
        ceiling = float(np.percentile(weights, 80))
        weights = np.minimum(weights, ceiling)

        if weights.sum() > 0.0:
            weighted = np.average(coords, axis=0, weights=weights)
            center = 0.5 * (center + weighted)

        offset = (
            center + [xs.start, ys.start] - (n - 1) / 2.0
        ) * px

        found.append([
            float(offset[0]),
            float(offset[1]),
            float(width * px),
            float(length * px),
            fill,
            snr,
        ])

    return np.asarray(found, dtype=float).reshape(-1, 6)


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
    side_sample = ratio[rods & (fill > 0.88) & (snr > 9.0)]

    side_aspect = (
        float(np.percentile(side_sample, 75))
        if len(side_sample) >= 6 else 0.0
    )

    shape = np.where(rods, np.maximum(ratio, side_aspect), ratio)
    cylinder_diameter = np.cbrt(1.5 * shape) * width
    compact_diameter = (
        np.sqrt(length * width)
        * np.where(length < 16.0, 1.0, 1.085)
    )
    diameter = np.where(rods, cylinder_diameter, compact_diameter)

    good = (
        (diameter >= sizes[0])
        & (diameter <= sizes[1])
        & (shape >= aspects[0])
        & (shape <= aspects[1])
        & (fill >= 0.80)
    )

    return good, diameter


def _pairs(first, second, guess, px):
    """Refine a proposed translation using mutual specimen matches."""
    if min(len(first), len(second)) < 2:
        return None

    a = first[:, :2]
    b = second[:, :2]
    tree = cKDTree(a)
    shift = np.asarray(guess, dtype=float).copy()

    for iteration in range(3):
        shifted = b + shift
        distance, match = tree.query(shifted)
        reverse = cKDTree(shifted).query(a)[1]

        radius = np.maximum(
            1.8 * px,
            np.minimum(
                0.40 * np.minimum(first[match, 2], second[:, 2]),
                4.0 * px,
            ),
        )
        if iteration == 0:
            radius = np.maximum(radius, 3.5 * px)

        valid = (
            (reverse[match] == np.arange(len(second)))
            & (distance <= radius)
        )

        if valid.sum() < 2:
            return None

        offsets = a[match[valid]] - b[valid]
        shift = np.median(offsets, axis=0)

    residual = float(np.median(np.linalg.norm(offsets - shift, axis=1)))
    return shift, int(valid.sum()), residual, b[valid]


def _register(first, second, width, px, expected):
    """Find a nonperiodic translation near the readout prediction."""
    if min(len(first), len(second)) < 3:
        return None

    expected = np.asarray(expected, dtype=float)
    a = first[np.argsort(-first[:, 5])[:300], :2]
    b = second[np.argsort(-second[:, 5])[:300], :2]
    delta = (a[:, None, :] - b[None, :, :]).reshape(-1, 2)

    search = max(8.0 * px, 0.12 * width)
    delta = delta[
        np.max(np.abs(delta - expected), axis=1) < search
    ]

    if len(delta) < 3:
        return None

    step = max(2.0 * px, 1.0)
    bins = int(math.ceil(2.0 * search / step)) + 2
    ij = np.floor((delta - expected + search) / step).astype(int)
    ij = np.clip(ij, 0, bins - 1)

    histogram = np.bincount(
        ij[:, 0] * bins + ij[:, 1],
        minlength=bins * bins,
    ).reshape(bins, bins)

    votes = ndi.uniform_filter(
        histogram.astype(np.float32), size=3, mode="constant"
    )
    peak = np.array(np.unravel_index(votes.argmax(), votes.shape))
    nearby = np.max(np.abs(ij - peak), axis=1) <= 1

    if nearby.sum() < 3:
        return None

    matched = _pairs(
        first, second, np.median(delta[nearby], axis=0), px
    )
    if matched is None:
        return None

    shift, hits, residual, _ = matched

    if (
        hits < 3
        or residual > 2.0 * px
        or np.max(np.abs(shift - expected)) > search
    ):
        return None

    def interior(features, offset):
        limit = width / 2.0 - 5.0 * px - 0.5 * features[:, 3]
        here = np.max(np.abs(features[:, :2]), axis=1)
        there = np.max(np.abs(features[:, :2] + offset), axis=1)
        return (here < limit) & (there < limit)

    total = int(
        interior(first, -shift).sum()
        + interior(second, shift).sum()
    )
    rate = min(1.0, 2.0 * hits / max(1, total))

    if rate < 0.35 and hits < 8:
        return None

    return shift, hits, float(rate), residual


def _phase(first, second, px, travel):
    """Measure camera translation from overlapping specimen texture."""
    n = min(len(first), len(second))

    if n < 96 or travel <= 0.0:
        return None

    def prepare(image):
        inset = (len(image) - n) // 2
        image = image[inset:inset + n, inset:inset + n]
        image = np.asarray(image, dtype=np.float32)

        # Remove slowly varying illumination and suppress the detector
        # boundary before testing for moving specimen structure.
        image = image - ndi.gaussian_filter(image, 6.0)
        scale = float(np.percentile(np.abs(image), 99.8))

        if scale <= 0.0:
            return None

        image = np.clip(image / scale, -2.5, 2.5)
        image -= image.mean()

        edge = max(4, n // 12)
        taper = np.ones(n, dtype=np.float32)
        ramp = np.sin(np.linspace(0.0, np.pi / 2.0, edge)) ** 2
        taper[:edge] = ramp
        taper[-edge:] = ramp[::-1]

        return image * taper[:, None] * taper[None, :]

    a = prepare(first)
    b = prepare(second)

    if a is None or b is None:
        return None

    cross = rfft2(a) * np.conj(rfft2(b))
    magnitude = np.abs(cross)
    floor = max(float(np.median(magnitude)) * 0.1, 1e-12)

    # Partial whitening retains broad, low-noise specimen features.
    correlation = irfft2(
        cross / np.maximum(magnitude, floor) ** 0.75,
        s=(n, n),
    )

    coords = np.arange(n, dtype=float)
    coords[coords > n // 2] -= n
    distances = np.hypot(coords[:, None], coords[None, :]) * px

    valid = (
        (distances > max(3.0 * px, 0.30 * travel))
        & (distances < min(1.60 * travel, 0.48 * n * px))
    )

    if not np.any(valid):
        return None

    search = np.where(valid, correlation, -np.inf)
    iy, ix = np.unravel_index(np.argmax(search), search.shape)
    peak = float(correlation[iy, ix])

    background = correlation[valid]
    mean = float(np.median(background))
    sigma = float(np.std(background))
    psr = (peak - mean) / max(sigma, 1e-12)

    if psr < 6.0:
        return None

    def subpixel(before, center, after):
        denominator = before - 2.0 * center + after
        if abs(denominator) < 1e-12:
            return 0.0
        return float(np.clip(
            0.5 * (before - after) / denominator, -0.5, 0.5
        ))

    dx = subpixel(
        correlation[iy, (ix - 1) % n],
        peak,
        correlation[iy, (ix + 1) % n],
    )
    dy = subpixel(
        correlation[(iy - 1) % n, ix],
        peak,
        correlation[(iy + 1) % n, ix],
    )

    shift = np.array([coords[ix] + dx, coords[iy] + dy]) * px

    # Independently verify the phase peak on the actual shared pixels.
    sx = int(round(shift[0] / px))
    sy = int(round(shift[1] / px))
    x0, x1 = max(0, sx), min(n, n + sx)
    y0, y1 = max(0, sy), min(n, n + sy)

    if x1 - x0 < 32 or y1 - y0 < 32:
        return None

    aa = a[y0:y1, x0:x1]
    bb = b[y0 - sy:y1 - sy, x0 - sx:x1 - sx]
    norm = math.sqrt(float(np.sum(aa * aa)) * float(np.sum(bb * bb)))
    correlation_coefficient = float(np.sum(aa * bb)) / max(norm, 1e-12)

    if correlation_coefficient < 0.08:
        return None

    return shift, float(psr), float(correlation_coefficient)


def _basis(measurements):
    """Construct a camera basis from independently measured stage moves."""
    axes = np.eye(2)
    gains = np.ones(2)
    directions = {}

    for axis, measurement in measurements.items():
        move, shift = measurement
        vector = np.asarray(shift, dtype=float) / move[axis]
        gain = float(np.linalg.norm(vector))

        if not 0.30 <= gain <= 1.60:
            continue

        directions[axis] = vector / gain
        gains[axis] = gain

    if not directions:
        return axes, gains, "readout_only"

    if len(directions) == 2:
        raw = np.column_stack((directions[0], directions[1]))

        if abs(float(raw[:, 0] @ raw[:, 1])) < 0.12:
            u, _, vh = np.linalg.svd(raw)
            return u @ vh, gains, "two_axis"

    # One measured direction establishes sign and rotation. The
    # perpendicular direction remains an explicitly provisional estimate.
    axis = 0 if 0 in directions else 1
    vector = directions[axis]
    axes[:, axis] = vector

    if axis == 0:
        axes[:, 1] = [vector[1], -vector[0]]
    else:
        axes[:, 0] = [-vector[1], vector[0]]

    gains[1 - axis] = 1.0
    return axes, gains, "single_axis"


class _Field:
    """A measured detector field and its actual stage readout."""

    def __init__(self, position, n, seconds, group):
        self.position = np.asarray(position, dtype=float).copy()
        self.n = int(n)
        self.exposure = float(seconds)
        self.group = group
        self.image = None
        self.features = _EMPTY.copy()
        self.px = 0.0
        self.width = 0.0
        self.polarity = 1
        self.snr = 0.0
        self.tail = 0.0
        self.saturated = False
        self.coverage = {}
        self.center = None
        self.verified = False
        self.quality = -1.0

    @property
    def usable(self):
        return self.width > 0.0 and not self.saturated

    @property
    def illuminated(self):
        if not self.usable:
            return False
        if self.coverage["coverage_mode"] == "diffuse_background":
            return True
        return len(self.features) >= 2


def _merge(fields, axes, origin, sizes, aspects):
    """Convert observations to specimen coordinates and deduplicate."""
    observations = []

    for field_id, field in enumerate(fields):
        if field.center is None or not len(field.features):
            continue

        features = field.features
        good, diameter = _select(features, sizes, aspects)
        coordinates = origin + (field.center + features[:, :2]) @ axes

        inside = np.max(np.abs(coordinates - origin), axis=1) <= _HALF_ROI

        for index in np.flatnonzero(inside & good):
            observations.append((
                coordinates[index],
                float(diameter[index]),
                float(features[index, 5]),
                field_id,
                float(field.px),
            ))

    if not observations:
        return []

    xy = np.asarray([item[0] for item in observations])
    tree = cKDTree(xy)
    used = set()
    result = []

    order = sorted(
        range(len(observations)),
        key=lambda i: (
            -observations[i][2] / math.sqrt(observations[i][4]),
            observations[i][4],
        ),
    )

    for i in order:
        if i in used:
            continue

        group = [i]
        seen = {observations[i][3]}
        radius = 3.0 + 0.35 * observations[i][1]
        candidates = tree.query_ball_point(xy[i], radius)
        candidates.sort(key=lambda j: np.linalg.norm(xy[j] - xy[i]))

        for j in candidates:
            field_id = observations[j][3]

            if j in used or field_id in seen:
                continue

            tolerance = 3.0 + 0.35 * min(
                observations[i][1], observations[j][1]
            )

            if np.linalg.norm(xy[j] - xy[i]) <= tolerance:
                group.append(j)
                seen.add(field_id)

        used.update(group)

        if len(group) >= 2 or observations[i][2] >= 7.0:
            weights = np.array([
                min(observations[j][2], 30.0) / observations[j][4] ** 2
                for j in group
            ])
            result.append(
                np.average(xy[group], axis=0, weights=weights).tolist()
            )

    return sorted(result)


def run(microscope, **params) -> dict:
    sizes = tuple(map(float, params["size_nm"]))
    aspects = tuple(map(float, params["aspect"]))

    for low, high in (sizes, aspects):
        if not (0.0 <= low <= high < math.inf and high > 0.0):
            raise ValueError("Invalid particle size or aspect interval")

    start = time.monotonic()
    deadline = start + 59.0
    pilot_deadline = start + 12.0

    diag = {
        "frames": 0,
        "pilot_attempts": [],
        "dose_checks": [],
        "axis_checks": [],
        "optional_errors": [],
        "field_errors": [],
        "restore_errors": [],
        "unregistered_fields": 0,
        "closure_checks": 0,
        "repeat_rate": 0.0,
        "coverage": 0.0,
        "anchor_source": "initial_stage_readout",
        "calibration": "readout_only",
        "objective_aperture_used": False,
    }

    stage = microscope.specimen.stage
    initial = stage.position

    def xy(position):
        return np.array([position.x, position.y], dtype=float) * 1e9

    origin = xy(initial)
    diag["anchor_nm"] = origin.tolist()

    observations = []
    measurements = {}
    calibration_fields = {}
    costs = {512: [], 1024: []}
    rates = []

    axes = np.eye(2)
    gains = np.ones(2)
    base = None
    current_group = 0
    current_intensity = None
    current_mag = None
    stage_moved = False
    exposure = 0.15
    survey_fields = []

    def remaining():
        return deadline - time.monotonic()

    def estimate(n):
        if costs[n]:
            return float(np.median(costs[n]))
        if costs[512]:
            return float(np.median(costs[512])) * (
                1.8 if n == 1024 else 1.0
            )
        return 0.0

    def optional_error(operation, exc):
        diag["optional_errors"].append({
            "operation": operation,
            "error": repr(exc),
        })

    def restore_safely(operation, function, *args):
        try:
            function(*args)
        except Exception as exc:
            diag["restore_errors"].append({
                "operation": operation,
                "error": repr(exc),
            })

    def move_to(target):
        nonlocal stage_moved

        if remaining() < 0.35:
            raise _Budget("Stage movement budget reached")

        stage_moved = True
        stage.absolute_move(StagePosition(
            x=float(target[0] * 1e-9),
            y=float(target[1] * 1e-9),
        ))
        return xy(stage.position)

    def restore_stage():
        if stage_moved:
            stage.absolute_move(StagePosition(
                x=float(initial.x),
                y=float(initial.y),
            ))

    def capture(position, n, seconds, sign=None):
        """Acquire before consulting any optional optics interface."""
        if remaining() < estimate(n) + 0.30:
            raise _Budget("Survey acquisition budget reached")

        before = time.monotonic()
        acquired = microscope.acquisition.acquire_camera_image(
            CameraType.BM_CETA,
            int(n),
            float(seconds),
        )
        costs[n].append(time.monotonic() - before)
        diag["frames"] += 1

        data = np.asarray(acquired.data)
        image = np.asarray(data, dtype=np.float32)
        px = float(acquired.metadata.binary_result.pixel_size.x) * 1e9

        if (
            image.shape != (n, n)
            or not 0.0 < px < math.inf
            or not np.isfinite(image).all()
        ):
            raise _Incomplete("Invalid detector data or pixel-size metadata")

        field = _Field(position, n, seconds, current_group)
        field.px = px

        limit = 65000.0 if data.dtype == np.uint16 else 239000.0
        if np.issubdtype(data.dtype, np.integer):
            limit = min(limit, float(np.iinfo(data.dtype).max))

        peak = float(image.max())
        saturation = float(np.mean(image >= limit))
        field.saturated = bool(saturation > 0.0)

        interior, field.coverage = _interior(image)

        diag.update(
            pixel_size_nm=float(px),
            peak_counts=peak,
            saturated_fraction=saturation,
            exposure_s=float(seconds),
            **field.coverage,
        )

        if interior is None or field.saturated:
            return field

        field.image = np.ascontiguousarray(interior)
        field.width = float(len(interior) * px)
        measured_sign, field.snr, field.tail = _contrast(interior)
        field.polarity = measured_sign if sign is None else int(sign)

        field.features = _features(
            interior, px, sizes[0], field.polarity
        )

        # A sparse field may have a noise-dominated contrast tail.
        # Compare the opposite polarity using resolved particle cores.
        if sign is None and len(field.features) < 3:
            alternative = _features(
                interior, px, sizes[0], -field.polarity
            )
            if len(alternative) > len(field.features) + 1:
                field.features = alternative
                field.polarity *= -1

        # A readout-based estimate is available immediately, before
        # magnification queries, aperture access or stage calibration.
        field.center = (field.position - origin).copy()
        observations.append(field)

        good, _ = _select(field.features, sizes, aspects)
        selected = int(good.sum())

        sampling = min(
            1.0,
            max(sizes[0], 8.0) / max(3.5 * px, 1e-9),
        )
        field.quality = float(
            (selected + 0.20 * len(field.features))
            * sampling
            * field.coverage["crop_fraction"]
        )

        diag.update(
            peak_snr=float(field.snr),
            signal_components=int(len(field.features)),
            usable_field_nm=float(field.width),
        )

        if "first_frame" not in diag:
            diag["first_frame"] = {
                "pixel_size_nm": float(px),
                "field_nm": float(field.width),
                "exposure_s": float(seconds),
                "features": int(len(field.features)),
                "selected": selected,
                "polarity": int(field.polarity),
                "stage_nm": field.position.tolist(),
                **field.coverage,
            }

        return field

    def unsaturated(position, n, seconds, sign=None):
        """Backtrack exposure until the detector retains headroom."""
        for _ in range(5):
            field = capture(position, n, seconds, sign)

            if not field.saturated:
                return field

            diag["saturation_retries"] = (
                diag.get("saturation_retries", 0) + 1
            )

            if seconds <= 0.001:
                break

            seconds = max(0.001, 0.25 * seconds)

        return field

    def dose_pair(first):
        """Check recurring specimen locations at two measured doses."""
        if not first.usable:
            return first

        seconds = min(0.75, 2.4 * first.exposure)

        if seconds < 1.5 * first.exposure:
            seconds = 0.45 * first.exposure

        second = capture(
            first.position, first.n, seconds, first.polarity
        )

        if second.saturated:
            second = unsaturated(
                first.position,
                first.n,
                max(0.001, 0.45 * first.exposure),
                first.polarity,
            )

        if not second.usable:
            return first

        if abs(second.px / first.px - 1.0) > 0.01:
            raise _Incomplete("Pixel scale changed during dose measurement")

        low, high = sorted(
            (first, second), key=lambda item: item.exposure
        )
        matched = _pairs(
            low.features, high.features, np.zeros(2), high.px
        )

        hits = 0
        rate = 0.0
        span = 0.0
        displacement = None

        if matched is not None:
            shift, hits, _, points = matched
            displacement = float(np.linalg.norm(shift))
            rate = float(hits / max(1, len(low.features)))

            if hits >= 3:
                span = float(
                    np.min(np.ptp(points, axis=0))
                    / min(low.width, high.width)
                )

        dose_ratio = high.exposure / max(low.exposure, 1e-9)
        response = high.tail / max(low.tail, 1e-6)
        normalized = response / max(dose_ratio, 1e-9)

        spatial = (
            high.coverage["coverage_mode"] == "diffuse_background"
            or span >= 0.35
        )
        recurring = (
            hits >= 3
            and rate >= 0.50
            and displacement is not None
            and displacement <= max(3.0 * high.px, 0.01 * high.width)
        )
        linear = dose_ratio >= 1.4 and 0.35 <= normalized <= 2.2

        verified = bool(
            recurring
            and spatial
            and (linear or hits >= 8)
        )

        check = {
            "resolution": int(high.n),
            "exposures_s": [float(low.exposure), float(high.exposure)],
            "dose_ratio": float(dose_ratio),
            "normalized_response": float(normalized),
            "repeat_hits": int(hits),
            "repeat_rate": float(rate),
            "spatial_span": float(span),
            "stationary_shift_nm": displacement,
            "verified": verified,
        }
        diag["dose_checks"].append(check)

        best = max(
            (low, high),
            key=lambda item: (
                item.quality,
                len(item.features),
                item.snr,
            ),
        )

        if verified:
            best.verified = True
            best.quality *= 1.20

        return best

    def assess(first):
        """Select survey sampling using measured field size and contrast."""
        attempt = {
            "resolution": int(first.n),
            "exposure_s": float(first.exposure),
            "intensity": current_intensity,
            "features": int(len(first.features)),
            "saturated": bool(first.saturated),
            "crop_fraction": float(first.coverage.get("crop_fraction", 0.0)),
        }
        diag["pilot_attempts"].append(attempt)

        if not first.usable:
            attempt["result"] = (
                "saturated" if first.saturated else "beam_clipped"
            )
            return first

        candidate = first

        # Resolve a weak coarse image with a longer exposure before
        # paying the acquisition cost of high-resolution readout.
        if len(first.features) < 4 or first.snr < 8.0:
            candidate = dose_pair(first)

        needs_detail = (
            first.n == 512
            and (
                first.px > 5.5
                or sizes[0] < 3.5 * first.px
            )
        )

        if (
            needs_detail
            and candidate.illuminated
            and time.monotonic() < pilot_deadline
            and remaining() > estimate(1024) + 1.0
        ):
            detailed = unsaturated(
                first.position,
                1024,
                min(0.40, max(0.15, candidate.exposure)),
                candidate.polarity,
            )

            if detailed.usable:
                coarse_width = first.n * first.px
                fine_width = detailed.n * detailed.px

                if abs(fine_width / coarse_width - 1.0) <= 0.02:
                    if (
                        len(detailed.features) >= 3
                        or detailed.quality > candidate.quality
                    ):
                        candidate = detailed
                else:
                    attempt["sampling_warning"] = (
                        "Detector binning changed the physical field"
                    )

        if (
            not candidate.verified
            and candidate.usable
            and time.monotonic() < pilot_deadline
        ):
            candidate = dose_pair(candidate)

        attempt.update(
            result="verified" if candidate.verified else "provisional",
            selected_resolution=int(candidate.n),
            selected_features=int(len(candidate.features)),
            field_nm=float(candidate.width),
            peak_snr=float(candidate.snr),
        )
        return candidate

    def pilot(restore):
        nonlocal current_intensity, current_mag, current_group

        # This is deliberately the first instrument operation after
        # reading the initial stage position.
        first = unsaturated(origin, 512, 0.15)
        best = first
        best_settings = (None, None, 0)

        try:
            best = assess(first)
        except _Budget:
            return first
        except Exception as exc:
            optional_error("delivered_optics_pilot", exc)

        def adequate(field):
            return (
                field.usable
                and field.verified
                and len(field.features) >= 4
                and field.coverage["crop_fraction"] >= 0.90
            )

        if adequate(best):
            return best

        # Optional optics are consulted only after the initial frame
        # has been measured and retained.
        try:
            optics = microscope.optics
        except Exception as exc:
            optional_error("optics", exc)
            return best

        try:
            initial_intensity = float(optics.intensity)
            current_intensity = initial_intensity
        except Exception as exc:
            optional_error("intensity_read", exc)
            initial_intensity = None

        try:
            mag = optics.magnification
            initial_mag = mag.value
            current_mag = initial_mag
        except Exception as exc:
            optional_error("magnification_read", exc)
            mag = None
            initial_mag = None

        best_settings = (current_intensity, current_mag, current_group)
        intensity_saved = False
        mag_saved = False

        def set_intensity(value):
            nonlocal current_intensity, intensity_saved

            if value is None or initial_intensity is None:
                return

            value = float(np.clip(value, 0.005, 0.995))

            if (
                current_intensity is not None
                and abs(value - current_intensity) < 1e-6
            ):
                return

            if not intensity_saved:
                restore.callback(
                    restore_safely,
                    "intensity",
                    setattr,
                    optics,
                    "intensity",
                    initial_intensity,
                )
                intensity_saved = True

            optics.intensity = value
            current_intensity = value

        def set_mag(value, group):
            nonlocal current_mag, current_group, mag_saved

            if mag is None or value is None or group == current_group:
                return

            if not mag_saved:
                restore.callback(
                    restore_safely,
                    "magnification",
                    setattr,
                    mag,
                    "value",
                    initial_mag,
                )
                mag_saved = True

            mag.value = value
            current_mag = value
            current_group = group

        def score(field):
            if not field.usable:
                return -1.0

            return (
                field.quality
                + (3.0 if field.verified else 0.0)
                + min(len(field.features), 4) * 0.15
            )

        def trial():
            nonlocal best, best_settings

            if time.monotonic() >= pilot_deadline:
                return False

            candidate = unsaturated(origin, 512, 0.15)
            candidate = assess(candidate)

            if score(candidate) > score(best):
                best = candidate
                best_settings = (
                    current_intensity, current_mag, current_group
                )

            return adequate(candidate) and candidate is best

        def restore_best():
            intensity, value, group = best_settings
            set_mag(value, group)
            set_intensity(intensity)

        # Compare measured illumination on both sides of the delivered
        # setting. No particular intensity-to-beam mapping is assumed.
        if initial_intensity is not None:
            offsets = (0.12, -0.10, 0.23)

            for offset in offsets:
                if time.monotonic() >= pilot_deadline:
                    break

                try:
                    set_intensity(initial_intensity + offset)
                    if trial():
                        return best
                except _Budget:
                    break
                except Exception as exc:
                    optional_error("illumination_trial", exc)

        try:
            restore_best()
        except Exception as exc:
            optional_error("restore_best_illumination", exc)

        # A retracted objective has no readable active aperture on some
        # instruments. Never read its aperture or aperture list while
        # retracted. The optional trial uses its existing selection.
        if (
            time.monotonic() < pilot_deadline
            and not adequate(best)
            and (len(best.features) < 6 or best.snr < 12.0)
        ):
            objective = None
            inserted_by_us = False

            try:
                mechanisms = optics.aperture_mechanisms
                objective = mechanisms.objective
                state = str(objective.insertion_state).split(".")[-1].lower()

                if state == "retracted":
                    objective.insert()
                    inserted_by_us = True

                    state = str(
                        objective.insertion_state
                    ).split(".")[-1].lower()

                    if state == "inserted":
                        previous_best = best
                        trial()

                        if best is not previous_best and best.usable:
                            restore.callback(
                                restore_safely,
                                "objective_retract",
                                objective.retract,
                            )
                            inserted_by_us = False
                            diag["objective_aperture_used"] = True

                            if adequate(best):
                                return best

            except _Budget:
                pass
            except Exception as exc:
                optional_error("objective_aperture_trial", exc)
            finally:
                if inserted_by_us and objective is not None:
                    restore_safely(
                        "objective_trial_retract", objective.retract
                    )

        # Magnification is a recovery action for unresolved particles,
        # blank images or a beam that cannot cover a useful field.
        if (
            mag is not None
            and time.monotonic() < pilot_deadline
            and not adequate(best)
        ):
            try:
                available = [
                    item for item in mag.available_values
                    if float(item.nominal) > 0.0
                ]
                nominal = float(initial_mag.nominal)

                if nominal <= 0.0:
                    raise ValueError("Invalid delivered magnification")

                targets = (
                    nominal * 1.35,
                    nominal * 0.75,
                    nominal * 1.75,
                )
                choices = []
                seen = {nominal}

                for target in targets:
                    if not available:
                        break

                    selected = min(
                        available,
                        key=lambda item: abs(
                            math.log(float(item.nominal) / target)
                        ),
                    )
                    value = float(selected.nominal)

                    if value not in seen:
                        seen.add(value)
                        choices.append(selected)

            except Exception as exc:
                optional_error("magnification_choices", exc)
                choices = []

            for group, selected in enumerate(choices, start=1):
                if time.monotonic() >= pilot_deadline:
                    break

                try:
                    set_mag(selected, group)
                    if trial():
                        return best
                except _Budget:
                    break
                except Exception as exc:
                    optional_error("magnification_trial", exc)

        try:
            restore_best()
        except Exception as exc:
            optional_error("restore_best_optics", exc)

        return best

    def survey_capture(position):
        """Acquire a survey field and backtrack measured dose failures."""
        nonlocal exposure

        field = unsaturated(
            position, base.n, exposure, base.polarity
        )

        if field.usable and field.exposure < exposure:
            exposure = field.exposure

        if not field.usable:
            return field

        nominal_width = base.px * base.n

        if abs(field.px * field.n / nominal_width - 1.0) > 0.015:
            raise _Incomplete("Survey pixel scale changed unexpectedly")

        if (
            len(field.features) < 2
            and field.snr < 8.0
            and exposure < 0.50
            and remaining() > estimate(base.n) + 0.8
        ):
            longer = unsaturated(
                position,
                base.n,
                min(0.65, 2.3 * exposure),
                base.polarity,
            )

            if longer.usable and longer.quality > field.quality:
                field = longer

        return field

    def calibrate_axis(axis):
        """Compare measured image motion with a known stage translation."""
        if base.image is None or not base.usable:
            return

        for fraction in (0.26, -0.19, 0.35):
            if remaining() < estimate(base.n) + 0.8:
                return

            target = base.position.copy()
            target[axis] += fraction * base.width

            check = {
                "axis": int(axis),
                "command_nm": float(fraction * base.width),
            }
            diag["axis_checks"].append(check)

            try:
                position = move_to(target)
                move = position - base.position
                travel = abs(float(move[axis]))
                check["readout_delta_nm"] = move.tolist()

                if (
                    travel < max(5.0 * base.px, 0.07 * base.width)
                    or abs(move[1 - axis]) > 0.08 * travel
                ):
                    check["result"] = "insufficient_readout_motion"
                    continue

                field = survey_capture(position)

                if not field.usable or field.image is None:
                    check["result"] = "unusable_illumination"
                    continue

                phase = _phase(
                    base.image, field.image, base.px, travel
                )

                if phase is None:
                    check["result"] = "weak_or_stationary_correlation"
                    diag["unregistered_fields"] += 1
                    continue

                shift, psr, coefficient = phase
                check.update(
                    phase_shift_nm=shift.tolist(),
                    phase_peak_snr=float(psr),
                    overlap_correlation=float(coefficient),
                )

                matched = _pairs(
                    base.features, field.features, shift, base.px
                )

                if matched is not None:
                    refined, hits, residual, _ = matched
                    discrepancy = float(np.linalg.norm(refined - shift))

                    check.update(
                        feature_hits=int(hits),
                        feature_residual_nm=float(residual),
                        phase_feature_difference_nm=discrepancy,
                    )

                    if (
                        hits >= 3
                        and residual <= 2.0 * base.px
                        and discrepancy <= 3.5 * base.px
                    ):
                        shift = refined
                    elif hits >= 4 and discrepancy > 5.0 * base.px:
                        check["result"] = "inconsistent_feature_motion"
                        continue
                elif psr < 9.0 or coefficient < 0.15:
                    check["result"] = "insufficient_independent_evidence"
                    continue

                gain = float(np.linalg.norm(shift) / travel)

                if not 0.30 <= gain <= 1.60:
                    check["result"] = "implausible_motion_gain"
                    continue

                candidate = dict(measurements)
                candidate[axis] = (move, shift)

                if len(candidate) == 2:
                    _, _, mode = _basis(candidate)
                    if mode != "two_axis":
                        check["result"] = "nonorthogonal_motion"
                        continue

                measurements[axis] = (move, shift)
                calibration_fields[axis] = field
                check.update(
                    result="verified",
                    motion_gain=gain,
                    measured_shift_nm=shift.tolist(),
                )
                return

            except _Budget:
                return
            except Exception as exc:
                check["result"] = "measurement_error"
                check["error"] = repr(exc)
                diag["unregistered_fields"] += 1

    def update_geometry():
        nonlocal axes, gains

        axes, gains, mode = _basis(measurements)

        diag.update(
            calibration=mode,
            axis_gains=gains.tolist(),
            stage_to_camera=(axes * gains).tolist(),
            camera_to_specimen=axes.T.tolist(),
        )

        for field in observations:
            if base is None or field.group != base.group:
                continue
            field.center = ((field.position - origin) * gains) @ axes.T

        for axis, field in calibration_fields.items():
            if axis in measurements:
                field.center = (
                    ((base.position - origin) * gains) @ axes.T
                    + measurements[axis][1]
                )

    def overlap(first, second):
        half = (first.width + second.width) / 2.0
        shared = np.maximum(
            0.0, half - np.abs(first.center - second.center)
        )
        return float(
            np.prod(shared) / max(first.width * second.width, 1.0)
        )

    def register_field(field):
        """Refine the readout center without requiring registration."""
        predicted = ((field.position - origin) * gains) @ axes.T
        field.center = predicted.copy()

        if not field.usable:
            return

        candidates = [
            previous for previous in survey_fields
            if previous.usable
            and previous.center is not None
            and len(previous.features) >= 3
            and overlap(field, previous) >= 0.055
        ]
        candidates.sort(
            key=lambda previous: -overlap(field, previous)
        )

        verified = []

        for previous in candidates[:4]:
            expected = predicted - previous.center
            px = max(previous.px, field.px)
            width = min(previous.width, field.width)

            registration = _register(
                previous.features,
                field.features,
                width,
                px,
                expected,
            )

            if registration is None:
                continue

            shift, hits, rate, residual = registration
            measured = previous.center + shift
            difference = float(np.linalg.norm(measured - predicted))

            if difference > max(6.0 * px, 0.075 * width):
                continue

            if (
                np.linalg.norm(expected) > 0.15 * width
                and np.linalg.norm(shift) < 0.04 * width
            ):
                continue

            verified.append((measured, hits, rate, residual))

            if len(verified) >= 2:
                break

        if len(verified) >= 2:
            closure = float(
                np.linalg.norm(verified[0][0] - verified[1][0])
            )
            diag["closure_nm"] = closure

            if closure > max(4.0 * field.px, 0.012 * field.width):
                diag["unregistered_fields"] += 1
                return

            diag["closure_checks"] += 1

        if verified:
            weights = np.array([item[1] for item in verified], dtype=float)
            field.center = np.average(
                np.asarray([item[0] for item in verified]),
                axis=0,
                weights=weights,
            )
            field.verified = True

            for _, hits, rate, residual in verified:
                rates.append(float(rate))
                diag.update(
                    repeat_rate=float(rate),
                    overlap_hits=int(hits),
                    registration_residual_nm=float(residual),
                )
        else:
            diag["unregistered_fields"] += 1

    def gaps():
        """Measure the union of illuminated fields over the target square."""
        grid = np.linspace(-_HALF_ROI, _HALF_ROI, 61)
        roi = np.stack(np.meshgrid(grid, grid), axis=-1)
        camera = roi @ axes.T
        covered = np.zeros(camera.shape[:2], dtype=bool)

        for field in survey_fields:
            if not field.illuminated or field.center is None:
                continue

            margin = max(5.0 * field.px, 0.02 * field.width)
            covered |= (
                np.max(np.abs(camera - field.center), axis=2)
                < field.width / 2.0 - margin
            )

        diag["coverage"] = float(covered.mean())
        return camera[~covered]

    def visit(goal):
        """Move to an absolute readout target and retain the measured field."""
        target = origin + (np.asarray(goal, dtype=float) @ axes) / gains

        try:
            position = move_to(target)
            field = survey_capture(position)

            if not field.usable:
                diag["unregistered_fields"] += 1
                return False

            field.center = ((position - origin) * gains) @ axes.T

            try:
                register_field(field)
            except Exception as exc:
                diag["field_errors"].append({
                    "operation": "registration",
                    "error": repr(exc),
                })
                diag["unregistered_fields"] += 1

            survey_fields.append(field)

            # Registration during the survey uses particle coordinates.
            # Only the calibration reference needs its full detector data.
            field.image = None
            return field.illuminated

        except _Budget:
            raise
        except Exception as exc:
            diag["field_errors"].append({
                "operation": "field_acquisition",
                "target_nm": target.tolist(),
                "error": repr(exc),
            })
            return False

    def survey():
        """Tile the rotated ROI with approximately 25 percent overlap."""
        width = base.width
        stride = 0.75 * width

        if width <= 0.0:
            raise _Incomplete("No illuminated survey area")

        corners = np.array([
            [-_HALF_ROI, -_HALF_ROI],
            [-_HALF_ROI, _HALF_ROI],
            [_HALF_ROI, -_HALF_ROI],
            [_HALF_ROI, _HALF_ROI],
        ]) @ axes.T

        extent = np.max(np.abs(corners), axis=0)
        rings = np.maximum(
            0,
            np.ceil((extent - 0.46 * width) / stride).astype(int),
        )

        diag.update(
            planned_fields=int((2 * rings[0] + 1) * (2 * rings[1] + 1)),
            planned_overlap=0.25,
            stride_nm=float(stride),
        )

        # Work outward from the measured center. Finish nearby fields
        # first when a short acquisition budget limits total coverage.
        for ring in range(1, int(max(rings)) + 1):
            goals = []

            for y in range(-min(ring, int(rings[1])),
                           min(ring, int(rings[1])) + 1):
                for x in range(-min(ring, int(rings[0])),
                               min(ring, int(rings[0])) + 1):
                    if max(abs(x), abs(y)) != ring:
                        continue

                    goal = stride * np.array([x, y], dtype=float)
                    goals.append(goal)

            while goals:
                if remaining() < estimate(base.n) + 0.55:
                    return

                holes = gaps()
                if not len(holes):
                    return

                current = survey_fields[-1].center

                def utility(goal):
                    new_area = np.sum(
                        np.max(np.abs(holes - goal), axis=1)
                        < 0.46 * width
                    )
                    distance = np.linalg.norm(goal - current) / width
                    return float(new_area) - 8.0 * distance

                index = max(
                    range(len(goals)), key=lambda i: utility(goals[i])
                )
                goal = goals.pop(index)

                if any(
                    field.illuminated
                    and np.max(np.abs(goal - field.center)) < 0.15 * width
                    for field in survey_fields
                ):
                    continue

                if not np.any(
                    np.max(np.abs(holes - goal), axis=1) < 0.48 * width
                ):
                    continue

                visit(goal)

        # Retry actual uncovered areas, including blank carbon holes and
        # fields whose illuminated interior was smaller than the pilot.
        attempted = set()

        while remaining() > estimate(base.n) + 0.65:
            holes = gaps()

            if len(holes) < 12:
                break

            cells = np.floor(holes / (0.45 * width)).astype(int)
            unique, counts = np.unique(cells, axis=0, return_counts=True)
            chosen = None

            for index in np.argsort(-counts):
                key = tuple(int(value) for value in unique[index])
                if key not in attempted:
                    attempted.add(key)
                    chosen = unique[index]
                    break

            if chosen is None:
                break

            selected = np.all(cells == chosen, axis=1)
            point = holes[selected].mean(axis=0)

            nearest = min(
                (field.center for field in survey_fields),
                key=lambda center: np.linalg.norm(point - center),
            )
            direction = point - nearest
            largest = float(np.max(np.abs(direction)))

            if largest > 0.78 * width:
                direction *= 0.78 * width / largest

            visit(nearest + direction)

    with ExitStack() as restore:
        restore.callback(restore_safely, "stage", restore_stage)

        try:
            base = pilot(restore)
        except Exception as exc:
            diag["pilot_error"] = repr(exc)

        if base is None or not base.usable:
            available = [
                field for field in observations
                if field.usable and field.group == current_group
            ]
            if available:
                base = max(available, key=lambda field: field.quality)

        if base is not None and base.usable:
            exposure = base.exposure
            diag.update(
                field_nm=float(base.width),
                pixel_size_nm=float(base.px),
                survey_resolution=int(base.n),
                survey_exposure_s=float(exposure),
                pilot_features=int(len(base.features)),
                pilot_verified=bool(base.verified),
                pilot_seconds=round(time.monotonic() - start, 3),
                polarity=(
                    "bright_on_dark" if base.polarity > 0
                    else "dark_on_bright"
                ),
            )

            # If the delivered field is blank, seek a nearby piece of
            # specimen before attempting image-motion calibration.
            if len(base.features) < 3:
                for offset in ((0.45, 0.0), (0.0, -0.55), (-0.65, 0.35)):
                    if remaining() < estimate(base.n) + 1.0:
                        break

                    try:
                        position = move_to(
                            origin + base.width * np.asarray(offset)
                        )
                        candidate = unsaturated(
                            position, base.n, exposure
                        )

                        if (
                            candidate.usable
                            and len(candidate.features) > len(base.features)
                        ):
                            base = candidate
                            exposure = candidate.exposure

                        if len(base.features) >= 4:
                            break

                    except Exception as exc:
                        diag["field_errors"].append({
                            "operation": "blank_field_recovery",
                            "error": repr(exc),
                        })

            for axis in (0, 1):
                try:
                    calibrate_axis(axis)
                except Exception as exc:
                    diag["field_errors"].append({
                        "operation": "axis_calibration",
                        "axis": int(axis),
                        "error": repr(exc),
                    })

            try:
                update_geometry()
            except Exception as exc:
                diag["calibration_error"] = repr(exc)
                axes = np.eye(2)
                gains = np.ones(2)

                for field in observations:
                    field.center = field.position - origin

            # Keep calibration fields even when correspondence failed.
            # Their measured stage positions still provide coordinates.
            survey_fields.extend(
                field for field in observations
                if field.group == base.group
                and field.usable
                and abs(field.px / base.px - 1.0) <= 0.015
            )

            if not survey_fields:
                survey_fields.append(base)

            for field in observations:
                field.image = None

            try:
                survey()
            except _Budget as exc:
                diag["budget_reason"] = str(exc)
            except Exception as exc:
                diag["survey_error"] = repr(exc)

        else:
            diag["reason"] = "No usable illuminated detector field"

    # All optical changes and stage movements have been restored.
    # Registration is an accuracy improvement, never an output gate.
    if base is not None and base.usable:
        fields = [
            field for field in observations
            if field.group == base.group and field.usable
        ]
    else:
        fields = [field for field in observations if field.usable]

    for field in fields:
        if field.center is None:
            field.center = ((field.position - origin) * gains) @ axes.T

    positions = _merge(fields, axes, origin, sizes, aspects)

    if survey_fields:
        gaps()

    if rates:
        diag["min_repeat_rate"] = float(min(rates))
        diag["mean_repeat_rate"] = float(np.mean(rates))

    for n in (512, 1024):
        if costs[n]:
            diag[f"median_frame_{n}_seconds"] = float(np.median(costs[n]))

    if diag["calibration"] != "two_axis":
        diag.setdefault(
            "reason",
            "Incomplete stage calibration, provisional coordinates retained",
        )
    elif diag["coverage"] < 0.97:
        diag.setdefault("reason", "Incomplete illuminated survey coverage")
    elif not diag["closure_checks"]:
        diag.setdefault("reason", "Independent mosaic closure unavailable")
    elif not diag.get("pilot_verified", False):
        diag.setdefault("reason", "Pilot recurrence was not fully verified")

    if diag["restore_errors"]:
        diag.setdefault("reason", "Instrument restoration was incomplete")

    diag.update(
        fields=int(len(fields)),
        detections=int(len(positions)),
        elapsed_s=round(time.monotonic() - start, 3),
    )

    return {
        "positions_nm": positions,
        "reliable": "reason" not in diag,
        "diagnostics": diag,
    }
