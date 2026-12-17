"""Stitch bright-field particle detections at fixed magnification.

Calibrate the camera axes and stage gain from the specimen itself. Two
overlapping fields cover the 2 µm square. Associate repeated detections in
the starting coordinate system, then clip the merged centers to the box.
"""

import math
from typing import NamedTuple

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from scipy import fft, ndimage
from scipy.spatial import cKDTree

SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": (
        "Register overlapping bright-field images at one magnification, stitch "
        "particle positions and count unique centers inside the requested region."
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


def _mad(values: np.ndarray) -> float:
    if not values.size:
        return 0.0
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)) / 0.67448975)


def _prepare(raw: np.ndarray, pixel_nm: float, center: np.ndarray, exposure: float, level: float):
    height, width = raw.shape
    smooth = ndimage.gaussian_filter(raw, 1.5)
    illuminated = smooth > 0.55 * level

    if illuminated.mean() < 0.18:
        return None

    full_lit = bool(illuminated.mean() > 0.995)

    if full_lit:
        yy = np.minimum(np.arange(height), height - 1 - np.arange(height)) + 1
        xx = np.minimum(np.arange(width), width - 1 - np.arange(width)) + 1
        clearance = np.minimum(yy[:, None], xx[None, :]).astype(np.float32)
        width_bg = round(2.0 * np.clip(26.0 / pixel_nm, 8.0, 40.0)) | 1
        background = ndimage.uniform_filter(raw, size=width_bg, mode="nearest")
        background = ndimage.uniform_filter(background, size=width_bg, mode="nearest")
        margin = max(8.0, 14.0 / pixel_nm)
        mask = (clearance > margin) & (background > 0.75 * level) & (background < 1.25 * level)
        if mask.mean() < 0.15:
            return None
        contrast = 1.0 - raw / np.maximum(background, 0.25 * level)
        return _Frame(
            center.copy(),
            pixel_nm,
            contrast.astype(np.float32),
            mask,
            clearance,
            float(level),
            float(exposure),
        )

    labels, number = ndimage.label(illuminated)
    if not number:
        return None

    areas = np.bincount(labels.ravel())
    areas[0] = 0
    illuminated = ndimage.binary_fill_holes(labels == int(np.argmax(areas)))
    if illuminated.mean() < 0.20:
        return None

    clearance = ndimage.distance_transform_edt(np.pad(illuminated, 1, mode="constant"))[
        1:-1, 1:-1
    ].astype(np.float32)

    width_bg = round(2.0 * np.clip(26.0 / pixel_nm, 8.0, 40.0)) | 1
    weight = illuminated.astype(np.float32)
    background = raw * weight
    for _ in range(3):
        background = ndimage.uniform_filter(background, size=width_bg, mode="constant")
        weight = ndimage.uniform_filter(weight, size=width_bg, mode="constant")
    background /= np.maximum(weight, 1e-6)

    margin = max(10.0, 0.046 * min(raw.shape))
    mask = (clearance > margin) & (background > 0.80 * level) & (background < 1.18 * level)
    if mask.mean() < 0.15:
        return None

    contrast = np.zeros_like(raw, dtype=np.float32)
    contrast[illuminated] = 1.0 - raw[illuminated] / np.maximum(background[illuminated], 0.25 * level)
    return _Frame(
        center.copy(),
        pixel_nm,
        contrast,
        mask,
        clearance,
        float(level),
        float(exposure),
    )


def _noise_level(frame: _Frame) -> float:
    image = frame.image
    mask = frame.mask
    difference = 0.5 * (image[:-1, :-1] - image[1:, :-1] - image[:-1, 1:] + image[1:, 1:])
    valid = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    measured = _mad(difference[valid])
    return max(measured, 0.65 / math.sqrt(max(frame.level, 1.0)))


def _local_candidates(
    response: np.ndarray, valid: np.ndarray, shot_noise: float, radius: float, min_snr: float
):
    height, width = response.shape
    block = max(48, round(18.0 * radius))
    padding = max(8, block // 4)

    maxima = ndimage.maximum_filter(response, size=5, mode="nearest")
    candidates = valid & (response == maxima) & (response > min_snr * shot_noise)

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
            keep = snr >= min_snr

            if keep.any():
                results.append(
                    np.column_stack(
                        (
                            xs[keep],
                            ys[keep],
                            amplitudes[keep],
                            snr[keep],
                        )
                    )
                )

    if not results:
        return np.empty((0, 4), dtype=float)
    return np.vstack(results)


def _peak_offset(left, center, right):
    """Locate a concave peak between adjacent samples on one detector scale."""
    curvature = 2 * center - left - right
    offset = np.divide(0.5 * (right - left), curvature, out=np.zeros_like(center), where=curvature > 0)
    return np.clip(offset, -0.5, 0.5)


def _detect(frame: _Frame, min_snr: float = 5.25, min_radius_px: float = 2.4) -> _Tile:
    image = frame.image
    pixel = frame.pixel_nm
    noise = _noise_level(frame)
    height, width = image.shape

    angles = np.arange(16) * (2.0 * math.pi / 16.0)
    cosines = np.cos(angles)
    sines = np.sin(angles)

    sigma = float(min_radius_px) / 1.92
    fine = ndimage.gaussian_filter(image, sigma)
    middle = ndimage.gaussian_filter(fine, sigma)

    max_radius = min(48.0 / pixel, 0.055 * min(image.shape))
    stride = 1
    candidates = []

    while min(fine.shape) >= 32 and float(min_radius_px) * stride <= max_radius:
        coarse = ndimage.gaussian_filter(middle, math.sqrt(2.0) * sigma)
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

            valid = mask & (clearance > 2.35 * radius_px)
            if valid.sum() < 200:
                continue

            response = inner - outer
            shot_noise = 0.189235 * noise / (blur * stride)
            peaks = _local_candidates(response, valid, shot_noise, radius, min_snr)
            if not len(peaks):
                continue

            xs = peaks[:, 0].astype(int)
            ys = peaks[:, 1].astype(int)
            strengths = peaks[:, 2]
            snr = peaks[:, 3]

            h = max(1, round(0.65 * radius))
            in_bounds = (
                (xs >= h) & (xs < response.shape[1] - h) & (ys >= h) & (ys < response.shape[0] - h)
            )
            if not in_bounds.any():
                continue
            xs, ys, strengths, snr = (xs[in_bounds], ys[in_bounds], strengths[in_bounds], snr[in_bounds])

            center_response = response[ys, xs]
            hxx = 2.0 * center_response - response[ys, xs - h] - response[ys, xs + h]
            hyy = 2.0 * center_response - response[ys - h, xs] - response[ys + h, xs]
            hxy = 0.25 * (
                response[ys + h, xs + h]
                - response[ys + h, xs - h]
                - response[ys - h, xs + h]
                + response[ys - h, xs - h]
            )

            trace = hxx + hyy
            anisotropy = np.sqrt((hxx - hyy) ** 2 + 4.0 * hxy**2)
            round_peak = (trace > 0.0) & (anisotropy < 0.60 * trace)
            if not round_peak.any():
                continue

            xs = xs[round_peak]
            ys = ys[round_peak]
            strengths = strengths[round_peak]
            snr = snr[round_peak]

            rx = xs[:, None] + 1.90 * radius * cosines
            ry = ys[:, None] + 1.90 * radius * sines
            ring = ndimage.map_coordinates(inner, [ry, rx], order=1, mode="nearest")
            peak_in = inner[ys, xs]
            differences = peak_in[:, None] - ring

            # Reject 1D curved ridges (e.g. carbon-hole Fresnel fringes) where
            # opposite directions on a 1.55*radius ring stay strongly dark.
            rx_opp = xs[:, None] + 1.55 * radius * cosines
            ry_opp = ys[:, None] + 1.55 * radius * sines
            ring_opp = ndimage.map_coordinates(inner, [ry_opp, rx_opp], order=1, mode="nearest")
            opp_ridge = np.minimum(ring_opp[:, :8], ring_opp[:, 8:]).max(axis=1)

            accept = (
                (peak_in > 0.0)
                & (opp_ridge < 0.18 * np.maximum(peak_in, 1e-9))
                & ((differences > 0.55 * strengths[:, None]).sum(axis=1) >= 13)
                & (np.median(differences, axis=1) > 1.05 * strengths)
            )

            # At coarse scales one index can exceed the entire matching radius.
            # Refine *before* mapping these centers back to camera pixels.
            x0, y0 = xs[accept], ys[accept]
            peak = response[y0, x0]
            x_refined = x0 + _peak_offset(response[y0, x0 - 1], peak, response[y0, x0 + 1])
            y_refined = y0 + _peak_offset(response[y0 - 1, x0], peak, response[y0 + 1, x0])
            for x, y, significance in zip(x_refined, y_refined, snr[accept]):
                candidates.append(
                    (
                        float(x) * stride,
                        float(y) * stride,
                        radius_px,
                        float(significance),
                    )
                )

        fine = coarse[::2, ::2]
        middle = coarser[::2, ::2]
        stride *= 2

    if not candidates:
        return _Tile(frame.center, pixel, frame.mask, np.empty((0, 4), dtype=float))

    peaks = np.asarray(candidates, dtype=float)
    peaks = peaks[np.argsort(-peaks[:, 3])]

    tree = cKDTree(peaks[:, :2])
    selected = np.zeros(len(peaks), dtype=bool)
    suppressed = np.zeros(len(peaks), dtype=bool)

    for i, peak in enumerate(peaks):
        if suppressed[i]:
            continue
        neighbors = tree.query_ball_point(peak[:2], 1.20 * peak[2])
        if selected[neighbors].any():
            continue
        selected[i] = True
        suppressed[neighbors] = True

    peaks = peaks[selected].copy()
    origin = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    peaks[:, :2] = (peaks[:, :2] - origin) * pixel
    peaks[:, 2] *= pixel

    return _Tile(frame.center, pixel, frame.mask, peaks)


_REG_N = 512


def _pad_spectrum(contrast):
    """Bandpass + 2x zero-padded rfft2 for wrap-free linear phase correlation."""
    band = ndimage.gaussian_filter(contrast, 0.8) - ndimage.gaussian_filter(contrast, 3.0)
    band -= band.mean()
    n = band.shape[0]
    return fft.rfft2(band, s=(2 * n, 2 * n))


def _linear_shift(spec_a, spec_b, n=_REG_N, max_frac=0.8):
    """Unambiguous pixel displacement (x, y) from image a to image b."""
    cross = spec_a * spec_b.conj()
    power = np.abs(cross)
    if not power.any():
        return np.zeros(2), 0.0
    corr = fft.irfft2(cross / np.sqrt(power + 0.04 * power.mean()))
    m = 2 * n
    lim = int(max_frac * n)
    if lim < n:
        corr[lim + 1 : m - lim, :] = -np.inf
        corr[:, lim + 1 : m - lim] = -np.inf
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    height = float(corr[peak])
    valid = corr[np.isfinite(corr)]
    std = float(valid.std()) if valid.size else 1.0
    shift = np.array(peak, dtype=float)
    for axis in (0, 1):
        left, right = list(peak), list(peak)
        left[axis] = (peak[axis] - 1) % m
        right[axis] = (peak[axis] + 1) % m
        a, b = float(corr[tuple(left)]), float(corr[tuple(right)])
        denom = a + b - 2.0 * height
        if np.isfinite(a) and np.isfinite(b) and denom != 0.0:
            shift[axis] += 0.5 * (a - b) / denom
    shift = shift[::-1]
    shift = np.where(shift > n, shift - m, shift)
    return shift, float(height / max(std, 1e-12))


def _calibrate(displacements, commands):
    """Find the nearest orthogonal map, allowing a reflected camera and unequal stage gains."""
    vectors = np.asarray(displacements) / np.asarray(commands)[:, None]
    gains = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(gains).all() or min(gains) < 0.2:
        raise ValueError("Unresolved stage response")
    basis = vectors / gains[:, None]
    if abs(basis[0] @ basis[1]) > 0.25:
        raise ValueError("Inconsistent calibration axes")
    left, _, right = np.linalg.svd(basis)
    return left @ right, gains


def _stitch(tiles, rotation, lower, upper):
    """Stitch in specimen coordinates. Merge only matches across different tiles."""
    candidates = []
    pitch = tiles[0].pixel_nm
    # Two to three pixels allow for peak quantization, noise and residual shift.
    radius = 3 * pitch
    for i, tile in enumerate(tiles):
        positions = tile.peaks[:, :2] @ rotation.T + tile.center
        for point, peak in zip(positions, tile.peaks):
            if peak[3] >= 6 and np.all(point >= lower - radius) and np.all(point <= upper + radius):
                candidates.append((point, i, peak[3]))
    if not candidates:
        return 0, 0, 0
    points = np.array([c[0] for c in candidates])
    tree = cKDTree(points)
    used = set()
    count = 0
    merged = 0
    for k in np.argsort([-c[2] for c in candidates]):
        if k in used:
            continue
        point, i, _ = candidates[k]
        used.add(k)
        neighbors = sorted(
            tree.query_ball_point(point, radius), key=lambda j: np.linalg.norm(point - points[j])
        )
        group = [k]
        sources = {i}
        for j in neighbors:
            other = candidates[j][1]
            if j in used or other in sources:
                continue
            used.add(j)
            sources.add(other)
            group.append(j)
        center = points[group].mean(axis=0)
        merged += len(group) - 1
        count += int(np.all(center >= lower) and np.all(center <= upper))
    return count, len(points), merged


def _coverage(tiles, rotation, lower, upper):
    """Fraction of a regular grid covered by valid image masks, including the four corners."""
    grid = np.stack(np.meshgrid(*np.linspace(lower, upper, 51).T), axis=-1).reshape(-1, 2)
    covered = np.zeros(len(grid), bool)
    for tile in tiles:
        h, w = tile.mask.shape
        xy = (grid - tile.center) @ rotation / tile.pixel_nm + np.array([w - 1, h - 1]) * 0.5
        x, y = np.rint(xy).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        covered[inside] |= tile.mask[y[inside], x[inside]]
    return float(covered.mean())


def run(microscope, **params) -> dict:
    """Keep the initial magnification so all translations refer to the same image frame."""
    region = np.asarray(params["region_nm"], dtype=float)
    if region.shape != (4,) or not np.isfinite(region).all():
        raise ValueError("region_nm must contain four finite coordinates")
    lower, upper = np.minimum(region[:2], region[2:]), np.maximum(region[:2], region[2:])
    if np.any(upper <= lower):
        return {"count": 0, "reliable": True}
    stage = microscope.specimen.stage
    optics = microscope.optics
    focus = optics.focusing.tem
    start = stage.position
    start_x, start_y = float(start.x), float(start.y)
    origin = np.array([start_x, start_y]) * 1e9
    initial_focus, initial_level = focus.defocus, optics.intensity
    target = (lower + upper) * 0.5
    quality = []
    tiles = []
    previous = None
    center = np.zeros(2)
    pitch = None
    frames = 0

    def acquire(delta=None, *, survey=True):
        nonlocal previous, center, pitch, frames
        if delta is not None:
            stage.relative_move(StagePosition(x=float(delta[0]) * 1e-9, y=float(delta[1]) * 1e-9))
        # Keep the detector readout constant. Bin in memory only for registration.
        img = microscope.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.5)
        frames += 1
        raw = np.asarray(img.data, dtype=np.float32)
        pixel = img.metadata.binary_result.pixel_size.x * 1e9
        binned = raw.reshape(512, 2, 512, 2).mean(axis=(1, 3))
        # Estimate the illuminated background even when the beam covers less
        # than half the frame. The detector masks the dark perimeter.
        level = float(np.percentile(binned[::4, ::4], 85))
        if level <= 50 or not np.isfinite(pixel) or pixel <= 0:
            raise ValueError("Unusable camera frame")
        spectrum = _pad_spectrum(1 - binned / level)
        pitch = pixel * 2
        if previous is not None:
            shift, q = _linear_shift(previous, spectrum)
            if not np.isfinite(q) or q < 10:
                raise ValueError("Insufficient shared image texture")
            quality.append(round(q, 2))
            center += shift * pitch
        previous = spectrum
        if not survey:
            frame = _prepare(raw, pixel, origin + center @ rotation.T, 3.5, level)
            if frame is None:
                raise ValueError("Insufficient illuminated area")
            tiles.append(_detect(frame, min_radius_px=1.7))
        return center.copy()

    try:
        optics.intensity = min(0.97, initial_level + 0.18)
        # A relative offset keeps the bright-field particle rims visible even
        # when the initial focus readout is an arbitrary zero.
        focus.defocus = initial_focus - 5.5e-6
        acquire()
        span = _REG_N * pitch
        travel = np.where(target >= origin, 1.0, -1.0) * np.clip(
            np.abs(target - origin), 0.30 * span, 0.46 * span
        )
        dx = acquire([travel[0], 0])
        dy = acquire([0, travel[1]]) - dx
        rotation, gains = _calibrate([dx, dy], travel)
        # Walk to the nearer side first. A single 2 µm target uses two overlapping fields.
        side = 1 if (origin + center @ rotation.T)[0] >= target[0] else -1
        offset = min(0.21 * span, (upper[0] - lower[0]) * 0.33)
        for sign in (side, -side):
            destination = target + np.array([sign * offset, 0.0])
            for _ in range(6):
                command = (destination - origin - center @ rotation.T) / gains
                # A per-axis cap allows long diagonal hops on a rotated camera.
                travel_nm = np.linalg.norm(command)
                if travel_nm < 0.6 * span:
                    acquire(command, survey=False)
                    break
                acquire(command * (0.48 * span / travel_nm))
            else:
                raise ValueError("Region outside reachable image chain")
        coverage = _coverage(tiles, rotation, lower, upper)
        count, raw_count, merged = _stitch(tiles, rotation, lower, upper)
        return {
            "count": count,
            "reliable": coverage >= 0.98,
            "diagnostics": {
                "frames": frames,
                "tiles": len(tiles),
                "pixel_nm": round(tiles[0].pixel_nm, 4),
                "stage_gains": gains.round(4).tolist(),
                "camera_to_stage": rotation.round(7).tolist(),
                "registration_quality": quality,
                "tile_centers_nm": [t.center.round(2).tolist() for t in tiles],
                "coverage": round(coverage, 4),
                "candidates": raw_count,
                "duplicates": merged,
            },
        }
    finally:
        try:
            stage.absolute_move(StagePosition(x=start_x, y=start_y))
        finally:
            try:
                focus.defocus = initial_focus
            finally:
                optics.intensity = initial_level
