"""Fast spread-beam bright-field TEM nanoparticle counter for raster_count."""
import math
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition


SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": (
        "Count nanoparticles in a rectangular specimen region using "
        "spread-beam bright-field TEM, fast 512px tiling, adaptive exposure "
        "and dark-beam recovery, opposite-ring ridge rejection, and "
        "polarity-aware local-SNR multiscale blob detection."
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
    def area(self) -> float:
        return float(self.mask.sum()) * self.pixel_nm ** 2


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
        width_bg = int(round(2.0 * np.clip(26.0 / pixel_nm, 8.0, 40.0))) | 1
        background = ndimage.uniform_filter(raw, size=width_bg, mode="nearest")
        background = ndimage.uniform_filter(background, size=width_bg, mode="nearest")
        margin = max(8.0, 14.0 / pixel_nm)
        mask = (
            (clearance > margin)
            & (background > 0.75 * level)
            & (background < 1.25 * level)
        )
        if mask.mean() < 0.15:
            return None
        contrast = 1.0 - raw / np.maximum(background, 0.25 * level)
        return _Frame(
            center.copy(), pixel_nm, contrast.astype(np.float32),
            mask, clearance, float(level), float(exposure),
        )

    labels, number = ndimage.label(illuminated)
    if not number:
        return None

    areas = np.bincount(labels.ravel())
    areas[0] = 0
    illuminated = ndimage.binary_fill_holes(labels == int(np.argmax(areas)))
    if illuminated.mean() < 0.20:
        return None

    clearance = ndimage.distance_transform_edt(
        np.pad(illuminated, 1, mode="constant")
    )[1:-1, 1:-1].astype(np.float32)

    width_bg = int(round(2.0 * np.clip(26.0 / pixel_nm, 8.0, 40.0))) | 1
    weight = illuminated.astype(np.float32)
    background = raw * weight
    for _ in range(3):
        background = ndimage.uniform_filter(background, size=width_bg, mode="constant")
        weight = ndimage.uniform_filter(weight, size=width_bg, mode="constant")
    background /= np.maximum(weight, 1e-6)

    margin = max(10.0, 0.046 * min(raw.shape))
    mask = (
        (clearance > margin)
        & (background > 0.80 * level)
        & (background < 1.18 * level)
    )
    if mask.mean() < 0.15:
        return None

    contrast = np.zeros_like(raw, dtype=np.float32)
    contrast[illuminated] = (
        1.0 - raw[illuminated] / np.maximum(background[illuminated], 0.25 * level)
    )
    return _Frame(
        center.copy(), pixel_nm, contrast, mask, clearance,
        float(level), float(exposure),
    )


def _noise_level(frame: _Frame) -> float:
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


def _local_candidates(response: np.ndarray, valid: np.ndarray, shot_noise: float, radius: float, min_snr: float):
    height, width = response.shape
    block = max(48, int(round(18.0 * radius)))
    padding = max(8, block // 4)

    maxima = ndimage.maximum_filter(response, size=5, mode="nearest")
    candidates = (
        valid
        & (response == maxima)
        & (response > min_snr * shot_noise)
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
            keep = snr >= min_snr

            if keep.any():
                results.append(np.column_stack((
                    xs[keep], ys[keep], amplitudes[keep], snr[keep],
                )))

    if not results:
        return np.empty((0, 4), dtype=float)
    return np.vstack(results)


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

            h = max(1, int(round(0.65 * radius)))
            in_bounds = (
                (xs >= h)
                & (xs < response.shape[1] - h)
                & (ys >= h)
                & (ys < response.shape[0] - h)
            )
            if not in_bounds.any():
                continue
            xs, ys, strengths, snr = (
                xs[in_bounds], ys[in_bounds], strengths[in_bounds], snr[in_bounds]
            )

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
            anisotropy = np.sqrt((hxx - hyy) ** 2 + 4.0 * hxy ** 2)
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

            for x, y, significance in zip(xs[accept], ys[accept], snr[accept]):
                candidates.append((
                    float(x) * stride,
                    float(y) * stride,
                    radius_px,
                    float(significance),
                ))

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


def run(microscope, **params) -> dict:
    region = np.asarray(params["region_nm"], dtype=float)
    if region.shape != (4,) or not np.isfinite(region).all():
        raise ValueError("region_nm must contain four finite coordinates")

    lower = np.minimum(region[:2], region[2:])
    upper = np.maximum(region[:2], region[2:])
    extent = upper - lower
    if np.any(extent <= 0):
        return {"count": 0, "reliable": True}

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
    initial_intensity = float(optics.intensity)
    initial_beam_shift = optics.deflectors.beam_shift
    beam_shift_changed = False
    intensity_changed = False

    available = [v for v in magnification.available_values if v.nominal > 0]

    def set_magnification(nominal: float):
        selected = min(available, key=lambda v: abs(math.log(v.nominal / nominal)))
        if magnification.value.nominal != selected.nominal:
            magnification.value = selected
        return selected

    def move_to(target: np.ndarray) -> np.ndarray:
        stage.absolute_move(StagePosition(
            x=float(target[0]) * 1e-9,
            y=float(target[1]) * 1e-9,
            a=0.0,
        ))
        return np.asarray(target, dtype=float)

    image_count = 0
    size = 512
    target_counts = 100000.0
    exposure = 4.5

    def grab_raw(exp_s: float, img_size: int = 512):
        nonlocal image_count
        im = microscope.acquisition.acquire_camera_image(
            CameraType.BM_CETA, int(img_size), float(exp_s)
        )
        image_count += 1
        raw = np.asarray(im.data, dtype=np.float32)
        dtype_max = float(np.iinfo(im.data.dtype).max) if np.issubdtype(im.data.dtype, np.integer) else 1e9
        px_nm = float(im.metadata.binary_result.pixel_size.x) * 1e9
        if not np.isfinite(px_nm) or px_nm <= 0:
            raise ValueError("Invalid camera pixel size")
        raw = np.where(np.isfinite(raw), raw, 0.0)
        pos = raw[raw > 10.0]
        level = float(np.percentile(pos, 85)) if pos.size >= 0.05 * raw.size else 0.0
        lit = float(np.mean(raw > 0.55 * max(level, 1.0))) if level > 50.0 else 0.0
        sat_cap = min(dtype_max - 5.0, 220000.0)
        clipped = float(np.mean(raw >= sat_cap))
        return raw, px_nm, level, lit, clipped, dtype_max

    def center_beam():
        nonlocal beam_shift_changed, intensity_changed
        intensity_changed = True

        def beam_centroid():
            et = 0.02
            arr = None
            for _ in range(3):
                raw_c, _, _, _, _, _ = grab_raw(et, 512)
                arr = raw_c
                mx = float(arr.max())
                if mx > 200000.0 and et > 0.002:
                    et = max(0.002, et * 0.25)
                    continue
                if mx < 80.0 and et < 0.25:
                    et = min(0.25, et * 4.0)
                    continue
                break
            hi = float(np.percentile(arr, 99.5))
            lo = float(np.percentile(arr, 15.0))
            if hi - lo < 40.0:
                return None
            m_lit = arr > lo + 0.35 * (hi - lo)
            if m_lit.mean() < 0.004 or m_lit.mean() > 0.92:
                return None
            ys, xs = np.nonzero(m_lit)
            w = arr[ys, xs] - lo
            return np.array([
                float(np.average(xs, weights=w)) - 255.5,
                float(np.average(ys, weights=w)) - 255.5,
            ], dtype=float)

        c0 = None
        for mag_try, inten_try in ((20000.0, 0.50), (20000.0, 0.58), (11000.0, 0.50)):
            set_magnification(mag_try)
            optics.intensity = inten_try
            c0 = beam_centroid()
            if c0 is not None:
                break

        if c0 is not None and float(np.linalg.norm(c0)) > 12.0:
            bs0 = optics.deflectors.beam_shift
            bx0, by0 = float(bs0.x), float(bs0.y)
            step = 0.30e-6
            beam_shift_changed = True
            optics.deflectors.beam_shift = Point(bx0 + step, by0)
            cx_p = beam_centroid()
            optics.deflectors.beam_shift = Point(bx0, by0 + step)
            cy_p = beam_centroid()
            optics.deflectors.beam_shift = Point(bx0, by0)
            if cx_p is not None and cy_p is not None:
                jac = np.column_stack(((cx_p - c0) / step, (cy_p - c0) / step))
                if abs(float(np.linalg.det(jac))) > 1e6:
                    cur = np.array([bx0, by0], dtype=float)
                    err = c0
                    for _ in range(2):
                        if float(np.linalg.norm(err)) <= 10.0:
                            break
                        delta = -np.linalg.solve(jac, err)
                        nd = float(np.linalg.norm(delta))
                        if nd > 4.0e-6:
                            delta *= 4.0e-6 / nd
                        cur = cur + delta
                        optics.deflectors.beam_shift = Point(float(cur[0]), float(cur[1]))
                        nxt = beam_centroid()
                        if nxt is None or float(np.linalg.norm(nxt)) >= float(np.linalg.norm(err)):
                            cur = cur - delta
                            optics.deflectors.beam_shift = Point(float(cur[0]), float(cur[1]))
                            break
                        err = nxt

    def acquire_first(actual_center: np.ndarray, target_mag: float):
        nonlocal exposure, intensity_changed
        optics.intensity = max(initial_intensity, 0.60)
        intensity_changed = True
        set_magnification(target_mag)

        raw, px_nm, level, lit, clipped, dtype_max = grab_raw(exposure, size)
        safe_target = min(target_counts, 0.60 * dtype_max)

        # If dark or strongly off-center (e.g., carryover beam_shift), recover illumination
        if lit < 0.70 or level < 1000.0:
            center_beam()
            optics.intensity = 0.62
            set_magnification(target_mag)
            raw, px_nm, level, lit, clipped, dtype_max = grab_raw(exposure, size)
            safe_target = min(target_counts, 0.60 * dtype_max)

            if lit < 0.55 or level < 500.0:
                for cand_i in (0.68, 0.75, 0.85):
                    optics.intensity = cand_i
                    raw, px_nm, level, lit, clipped, dtype_max = grab_raw(min(exposure, 2.0), size)
                    if lit >= 0.55 and level >= 500.0:
                        break

        # Tune exposure only if clipped or too dim/bright
        for _ in range(2):
            if level > 0.0 and (clipped > 0.001 or level < 0.15 * safe_target or level > 1.85 * safe_target):
                factor = 0.35 if clipped > 0.01 else safe_target / max(level, 1.0)
                updated = float(np.clip(exposure * factor, 0.002, 8.0))
                if abs(updated - exposure) > max(0.001, 0.08 * exposure):
                    exposure = updated
                    raw, px_nm, level, lit, clipped, dtype_max = grab_raw(exposure, size)
                    continue
            break

        if level < 500.0 or clipped > 0.01:
            return None
        return _prepare(raw, px_nm, actual_center, exposure, level)

    def acquire_tile(actual_center: np.ndarray):
        nonlocal exposure
        raw, px_nm, level, lit, clipped, dtype_max = grab_raw(exposure, size)
        safe_target = min(target_counts, 0.60 * dtype_max)
        if level > 0.0 and (clipped > 0.002 or level < 0.12 * safe_target or level > 2.1 * safe_target):
            exposure = float(np.clip(exposure * safe_target / max(level, 1.0), 0.002, 8.0))
            raw, px_nm, level, lit, clipped, dtype_max = grab_raw(exposure, size)
        if level < 500.0 or clipped > 0.01:
            return None
        return _prepare(raw, px_nm, actual_center, exposure, level)

    try:
        target_mag = 59000.0
        # Step -3.0 um relative to initial focus so a slight starting defocus offset
        # (e.g. +/-1.5 um from eucentric-plane initialization) never cancels to 0 um
        # Gaussian focus (near-zero bright-field phase contrast).
        focus.defocus = initial_focus - 3.0e-6

        nx0 = max(1, int(round(extent[0] / 1000.0)))
        ny0 = max(1, int(round(extent[1] / 1000.0)))
        first_target = np.array([
            lower[0] + 0.5 * extent[0] / nx0,
            lower[1] + 0.5 * extent[1] / ny0,
        ], dtype=float)
        actual0 = move_to(first_target)
        frame0 = acquire_first(actual0, target_mag)

        if frame0 is None:
            return {
                "count": 0,
                "reliable": False,
                "diagnostics": {"reason": "no_illuminated_frame", "image_batches": image_count},
            }

        # Check contrast polarity on tile 0: if carried-over strong overfocus inverted
        # bright-field phase contrast (bright cores stronger than dark cores), detect
        # inverted polarity automatically at zero extra acquisition cost.
        threshold = 6.0
        polarity = 1
        tile0 = _detect(frame0, min_snr=5.25)
        # Focus guard: if tile 0 landed near Gaussian zero-contrast focus (<12 peaks),
        # step an extra -2.5 um underfocus and keep the stronger-signal focus.
        if int(np.sum(tile0.peaks[:, 3] >= threshold)) < 12:
            focus.defocus = initial_focus - 5.5e-6
            fr_alt = acquire_tile(actual0)
            if fr_alt is not None:
                t_alt = _detect(fr_alt, min_snr=5.25)
                if int(np.sum(t_alt.peaks[:, 3] >= threshold)) > int(np.sum(tile0.peaks[:, 3] >= threshold)):
                    frame0, tile0 = fr_alt, t_alt
                else:
                    focus.defocus = initial_focus - 3.0e-6
        c_valid = frame0.image[frame0.mask]
        p_lo = float(np.percentile(c_valid, 0.1)) if c_valid.size else 0.0
        p_hi = float(np.percentile(c_valid, 99.9)) if c_valid.size else 0.0
        if -p_lo > 0.12 and -p_lo > 0.85 * max(p_hi, 0.01):
            tile0_inv = _detect(frame0._replace(image=-frame0.image), min_snr=5.25)
            score_dark = float(np.sum(tile0.peaks[tile0.peaks[:, 3] >= threshold, 3]))
            score_bright = float(np.sum(tile0_inv.peaks[tile0_inv.peaks[:, 3] >= threshold, 3]))
            if score_bright > 1.5 * max(score_dark, 1.0):
                polarity = -1
                tile0 = tile0_inv

        tiles = [tile0]

        usable_span = math.sqrt(max(tile0.area, 1.0))
        if frame0.mask.mean() > 0.78:
            nx = max(1, int(round(extent[0] / usable_span)))
            ny = max(1, int(round(extent[1] / usable_span)))
        else:
            nx = max(1, int(math.ceil(extent[0] / (0.75 * usable_span))))
            ny = max(1, int(math.ceil(extent[1] / (0.75 * usable_span))))

        nx = min(nx, 4)
        ny = min(ny, 4)

        pitch_x = extent[0] / nx
        pitch_y = extent[1] / ny
        xs = lower[0] + (np.arange(nx) + 0.5) * pitch_x
        ys = lower[1] + (np.arange(ny) + 0.5) * pitch_y

        targets = [
            np.array([xs[col], ys[row]], dtype=float)
            for row in range(ny)
            for col in (range(nx) if row % 2 == 0 else range(nx - 1, -1, -1))
        ]

        for target in targets:
            if float(np.linalg.norm(target - first_target)) < 0.25 * usable_span:
                continue
            actual = move_to(target)
            fr = acquire_tile(actual)
            if fr is not None:
                if polarity < 0:
                    fr = fr._replace(image=-fr.image)
                tiles.append(_detect(fr, min_snr=5.25))

        total_area = sum(t.area for t in tiles)
        total_peaks = sum(int(np.sum(t.peaks[:, 3] >= threshold)) for t in tiles)
        count_est = total_peaks * region_area / max(total_area, 1.0) if total_area > 0 else 0.0

        sweep = {}
        for th in (5.25, 6.0, 7.0, 8.0):
            tp = sum(int(np.sum(t.peaks[:, 3] >= th)) for t in tiles)
            sweep[str(th)] = round(tp * region_area / max(total_area, 1.0), 1)

        per_tile_est = [
            round(int(np.sum(t.peaks[:, 3] >= threshold)) * region_area / max(t.area, 1.0), 1)
            for t in tiles
        ]
        coverage = min(1.0, total_area / max(region_area, 1.0))

        return {
            "count": int(round(count_est)),
            "reliable": bool(len(tiles) >= max(1, nx * ny - 1) and coverage >= 0.70),
            "diagnostics": {
                "tiles": len(tiles),
                "grid": [nx, ny],
                "polarity": int(polarity),
                "pixel_size_nm": round(float(frame0.pixel_nm), 4),
                "exposure_s": round(float(exposure), 4),
                "illuminated_fraction": round(float(frame0.mask.mean()), 4),
                "coverage_fraction": round(float(coverage), 4),
                "threshold": threshold,
                "threshold_sweep": sweep,
                "per_tile_est": per_tile_est,
                "image_batches": int(image_count),
            },
        }
    finally:
        try:
            stage.absolute_move(StagePosition(x=initial_x, y=initial_y, a=initial_a))
        finally:
            try:
                if magnification.value.nominal != initial_mag.nominal:
                    magnification.value = initial_mag
            finally:
                try:
                    focus.defocus = initial_focus
                finally:
                    if intensity_changed:
                        optics.intensity = initial_intensity
                    if beam_shift_changed:
                        optics.deflectors.beam_shift = initial_beam_shift
