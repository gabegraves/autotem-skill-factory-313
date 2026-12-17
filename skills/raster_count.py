"""Stitch bright-field particle detections at fixed magnification.

Calibrate the camera axes and stage gain from the specimen itself. Two
overlapping fields cover the 2 µm square. Classify the specimen's physical
support topology from an inverse-Laplacian contrast map, then choose a
detector for each image:
  - flat/holey continuous support: multi-scale DoG bright-field blobs,
  - isolated straight elongated objects (rods/needles): orientation-resolved
    directional openings with collinear union-of-endpoints stitching,
  - filamentous/cellular support webs (lacey carbon): mass-thickness
    absorption excess above a 4-axis curve-following path opening paired with
    2D structure-tensor cornerness and coarse-halo corner merging.
Associate repeated detections in the starting coordinate system, then clip
the merged centers to the box.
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
    raw: np.ndarray | None = None


class _Tile(NamedTuple):
    center: np.ndarray
    pixel_nm: float
    mask: np.ndarray
    peaks: np.ndarray
    segments: np.ndarray = np.empty((0, 6), dtype=float)
    stitch_radius_px: float = 3.0


def _mad(values: np.ndarray) -> float:
    if not values.size:
        return 0.0
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)) / 0.67448975)


def _prepare(raw: np.ndarray, pixel_nm: float, center: np.ndarray, exposure: float, level: float):
    raw_f = np.asarray(raw, dtype=np.float32)
    height, width = raw_f.shape
    smooth = ndimage.gaussian_filter(raw_f, 1.5)
    illuminated = smooth > 0.55 * level

    if illuminated.mean() < 0.18:
        return None

    full_lit = bool(illuminated.mean() > 0.995)

    if full_lit:
        yy = np.minimum(np.arange(height), height - 1 - np.arange(height)) + 1
        xx = np.minimum(np.arange(width), width - 1 - np.arange(width)) + 1
        clearance = np.minimum(yy[:, None], xx[None, :]).astype(np.float32)
        width_bg = round(2.0 * np.clip(26.0 / pixel_nm, 8.0, 40.0)) | 1
        background = ndimage.uniform_filter(raw_f, size=width_bg, mode="nearest")
        background = ndimage.uniform_filter(background, size=width_bg, mode="nearest")
        margin = max(8.0, 14.0 / pixel_nm)
        mask = (clearance > margin) & (background > 0.75 * level) & (background < 1.25 * level)
        if mask.mean() < 0.15:
            return None
        contrast = 1.0 - raw_f / np.maximum(background, 0.25 * level)
        return _Frame(
            center.copy(),
            pixel_nm,
            contrast.astype(np.float32),
            mask,
            clearance,
            float(level),
            float(exposure),
            raw_f,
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
    background = raw_f * weight
    for _ in range(3):
        background = ndimage.uniform_filter(background, size=width_bg, mode="constant")
        weight = ndimage.uniform_filter(weight, size=width_bg, mode="constant")
    background /= np.maximum(weight, 1e-6)

    margin = max(10.0, 0.046 * min(raw_f.shape))
    mask = (clearance > margin) & (background > 0.80 * level) & (background < 1.18 * level)
    if mask.mean() < 0.15:
        return None

    contrast = np.zeros_like(raw_f, dtype=np.float32)
    contrast[illuminated] = 1.0 - raw_f[illuminated] / np.maximum(background[illuminated], 0.25 * level)
    return _Frame(
        center.copy(),
        pixel_nm,
        contrast,
        mask,
        clearance,
        float(level),
        float(exposure),
        raw_f,
    )


def _noise_level(frame: _Frame) -> float:
    image = frame.image
    mask = frame.mask
    difference = 0.5 * (image[:-1, :-1] - image[1:, :-1] - image[:-1, 1:] + image[1:, 1:])
    valid = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    measured = _mad(difference[valid])
    return max(measured, 0.65 / math.sqrt(max(frame.level, 1.0)))


def _tie_phase(raw: np.ndarray, mask: np.ndarray, level: float, k0: float = 0.018) -> np.ndarray:
    """Inverse-Laplacian contrast proxy, not a quantitative phase reconstruction."""
    lv = float(np.median(raw[mask][::8])) if mask.any() else float(level)
    d_i = (raw - lv) / max(lv, 1.0)
    pad = min(64, min(d_i.shape) // 4)
    padded = np.pad(d_i, pad, mode="reflect")
    hp, wp = padded.shape
    fy = fft.fftfreq(hp)
    fx = fft.rfftfreq(wp)
    k2 = (2.0 * math.pi) ** 2 * (fy[:, None] ** 2 + fx[None, :] ** 2)
    k0_rad = 2.0 * math.pi * k0
    filt = -1.0 / (k2 + k0_rad**2) * np.exp(-0.5 * (k2 / (2.0 * math.pi * 0.35) ** 2))
    phi_p = fft.irfft2(fft.rfft2(padded) * filt, s=(hp, wp))
    return phi_p[pad : pad + d_i.shape[0], pad : pad + d_i.shape[1]].astype(np.float32)


def _shift_op(arr: np.ndarray, dy: int, dx: int, op, fill: float) -> np.ndarray:
    h, w = arr.shape
    out = arr.copy()
    if dy == 0 and dx == 0:
        return out
    sy_src = slice(max(0, -dy), min(h, h - dy))
    sy_dst = slice(max(0, dy), min(h, h + dy))
    sx_src = slice(max(0, -dx), min(w, w - dx))
    sx_dst = slice(max(0, dx), min(w, w + dx))
    op(out[sy_dst, sx_dst], arr[sy_src, sx_src], out=out[sy_dst, sx_dst])
    if dy > 0:
        op(out[:dy, :], fill, out=out[:dy, :])
    elif dy < 0:
        op(out[h + dy :, :], fill, out=out[h + dy :, :])
    if dx > 0:
        op(out[:, :dx], fill, out=out[:, :dx])
    elif dx < 0:
        op(out[:, w + dx :], fill, out=out[:, w + dx :])
    return out


def _fast_line_open(img: np.ndarray, angle_rad: float, steps: tuple[int, ...]) -> np.ndarray:
    """Zero-shift 1D morphological opening along angle_rad via logarithmic doubling."""
    ux = math.cos(angle_rad)
    uy = math.sin(angle_rad)
    lo_fill = float(img.min())
    hi_fill = float(img.max())
    eroded = img
    for s in steps:
        eroded = _shift_op(eroded, int(round(s * uy)), int(round(s * ux)), np.minimum, hi_fill)
    dilated = eroded
    for s in steps:
        dilated = _shift_op(dilated, -int(round(s * uy)), -int(round(s * ux)), np.maximum, lo_fill)
    return dilated


def _path_open_axis(img: np.ndarray, length: int, mode: str) -> np.ndarray:
    """Monotone 8-connected curve-following path opening along one principal axis."""
    h, w = img.shape
    if mode == "NS":
        fwd_steps = [(-1, -1), (-1, 0), (-1, 1)]
        bwd_steps = [(1, -1), (1, 0), (1, 1)]
    elif mode == "EW":
        fwd_steps = [(-1, -1), (0, -1), (1, -1)]
        bwd_steps = [(-1, 1), (0, 1), (1, 1)]
    elif mode == "NE":
        fwd_steps = [(0, -1), (-1, -1), (-1, 0)]
        bwd_steps = [(0, 1), (1, 1), (1, 0)]
    else:
        fwd_steps = [(0, 1), (-1, 1), (-1, 0)]
        bwd_steps = [(0, -1), (1, -1), (1, 0)]

    cks = sorted({0, length // 4, length // 2, (3 * length) // 4, length})
    ck_set = set(cks)

    def _propagate(steps):
        saved = {}
        cur = img.copy()
        if 0 in ck_set:
            saved[0] = cur.copy()
        for t in range(1, length + 1):
            p = np.pad(cur, 1, mode="edge")
            m = np.maximum(
                p[1 + steps[0][0] : 1 + h + steps[0][0], 1 + steps[0][1] : 1 + w + steps[0][1]],
                p[1 + steps[1][0] : 1 + h + steps[1][0], 1 + steps[1][1] : 1 + w + steps[1][1]],
            )
            np.maximum(
                m,
                p[1 + steps[2][0] : 1 + h + steps[2][0], 1 + steps[2][1] : 1 + w + steps[2][1]],
                out=m,
            )
            cur = np.minimum(img, m)
            if t in ck_set:
                saved[t] = cur.copy()
        return saved

    fwd = _propagate(fwd_steps)
    bwd = _propagate(bwd_steps)
    out = np.full_like(img, -np.inf)
    for k in cks:
        if (length - k) in bwd:
            np.maximum(out, np.minimum(fwd[k], bwd[length - k]), out=out)
    return out


def _path_opening_4axis(img: np.ndarray, length: int = 32) -> np.ndarray:
    out = _path_open_axis(img, length, "NS")
    for mode in ("EW", "NE", "NW"):
        np.maximum(out, _path_open_axis(img, length, mode), out=out)
    return out


def _structure_tensor_maps(img: np.ndarray, sig_d: float = 0.85, sig_w: float = 2.3):
    """2D gradient structure tensor minor-eigenvalue SNR and anisotropy coherency."""
    gx = ndimage.gaussian_filter(img, sig_d, order=(0, 1))
    gy = ndimage.gaussian_filter(img, sig_d, order=(1, 0))
    jxx = ndimage.gaussian_filter(gx * gx, sig_w)
    jyy = ndimage.gaussian_filter(gy * gy, sig_w)
    jxy = ndimage.gaussian_filter(gx * gy, sig_w)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam2 = np.maximum(0.0, 0.5 * (tr - disc))
    coh = disc / np.maximum(tr, 1e-12)
    s2 = np.sqrt(lam2)
    bg_med = float(np.median(s2[::4, ::4]))
    s2_snr = (s2 - bg_med) / max(bg_med, 1e-9)
    return s2_snr.astype(np.float32), coh.astype(np.float32)


def _extract_straight_segments(
    phi_h: np.ndarray,
    mask_h: np.ndarray,
    stack_h: np.ndarray,
    aniso: np.ndarray,
    lin_med: np.ndarray,
    pixel_nm: float,
    full_shape: tuple[int, int],
) -> np.ndarray:
    """Detect isolated finite straight bars (needles/rods) across orientation slices."""
    vals = aniso[mask_h]
    med = float(np.median(vals))
    mad = max(_mad(vals), 1e-4)
    thr = med + max(8.0 * mad, 0.065)
    bw = (aniso > thr) & mask_h
    if bw.sum() < 24:
        return np.empty((0, 6), dtype=float)

    n_ang = stack_h.shape[0]
    best_k = np.argmax(stack_h, axis=0)
    phi_med = float(np.median(phi_h[mask_h]))
    phi_mad = max(_mad(phi_h[mask_h]), 1e-4)
    hh, hw = phi_h.shape
    origin = np.array([(full_shape[1] - 1) / 2.0, (full_shape[0] - 1) / 2.0])
    segs = []

    for k in range(n_ang):
        ang = k * math.pi / n_ang
        dk = np.minimum((best_k - k) % n_ang, (k - best_k) % n_ang)
        slice_bw = bw & (dk <= 1) & ((stack_h[k] - lin_med) > 0.65 * thr)
        if slice_bw.sum() < 24:
            continue
        lbl, _ = ndimage.label(slice_bw)
        for cid, sl in enumerate(ndimage.find_objects(lbl), 1):
            if sl is None:
                continue
            ys, xs = np.nonzero(lbl[sl] == cid)
            if len(xs) < 24:
                continue
            ys = ys + sl[0].start
            xs = xs + sl[1].start
            cx, cy = float(xs.mean()), float(ys.mean())
            dx, dy = xs - cx, ys - cy
            _, evecs = np.linalg.eigh(np.cov(dx, dy))
            maj, mn = evecs[:, 1], evecs[:, 0]
            pmaj = dx * maj[0] + dy * maj[1]
            pmin = dx * mn[0] + dy * mn[1]
            t0, t1 = float(pmaj.min()), float(pmaj.max())
            length = t1 - t0
            w_std = float(pmin.std())
            if length < 25.0 or w_std > 2.5 or length / max(w_std, 0.5) < 12.0:
                continue
            pca_ang = math.atan2(maj[1], maj[0]) % math.pi
            adiff = min(abs(pca_ang - ang), math.pi - abs(pca_ang - ang))
            if adiff > math.radians(16.0):
                continue

            seg_phi = float(np.median(phi_h[ys, xs]))
            trace_thr = max(phi_med + 2.2 * phi_mad, phi_med + 0.30 * (seg_phi - phi_med))
            mid_h = np.array([cx + 0.5 * (t0 + t1) * maj[0], cy + 0.5 * (t0 + t1) * maj[1]])

            def _walk(start: np.ndarray, udir: np.ndarray) -> np.ndarray:
                best = start.copy()
                gap = 0
                perp = np.array([-udir[1], udir[0]])
                for step in range(1, 320):
                    pt = start + step * udir
                    ix, iy = int(round(pt[0])), int(round(pt[1]))
                    if ix < 1 or ix >= hw - 1 or iy < 1 or iy >= hh - 1 or not mask_h[iy, ix]:
                        break
                    ixp = min(max(int(round(pt[0] + perp[0])), 0), hw - 1)
                    iyp = min(max(int(round(pt[1] + perp[1])), 0), hh - 1)
                    ixm = min(max(int(round(pt[0] - perp[0])), 0), hw - 1)
                    iym = min(max(int(round(pt[1] - perp[1])), 0), hh - 1)
                    val = max(float(phi_h[iy, ix]), float(phi_h[iyp, ixp]), float(phi_h[iym, ixm]))
                    if val > trace_thr:
                        best = pt
                        gap = 0
                    else:
                        gap += 1
                        if gap >= 6:
                            break
                return best

            e1_h = _walk(mid_h, -maj)
            e2_h = _walk(mid_h, maj)
            p1_nm = (e1_h * 2.0 + 0.5 - origin) * pixel_nm
            p2_nm = (e2_h * 2.0 + 0.5 - origin) * pixel_nm
            segs.append(
                (
                    float(p1_nm[0]),
                    float(p1_nm[1]),
                    float(p2_nm[0]),
                    float(p2_nm[1]),
                    float(w_std * 2.0 * pixel_nm),
                    float(aniso[ys, xs].mean() / mad),
                )
            )
    return np.asarray(segs, dtype=float) if segs else np.empty((0, 6), dtype=float)


def _detect_on_web(frame: _Frame) -> _Tile:
    """Detect compact & faceted particles on filamentous/cellular support webs.

    Uses mass-thickness absorption excess above a curve-following 4-axis path opening
    (which suppresses smooth curved carbon strands and Y-junctions without phase-wrapping
    sign inversion), confirmed by 2D gradient structure-tensor cornerness. Multiple
    absorption peaks inside one high-intensity coarse corner halo are merged into one
    faceted object.
    """
    raw = frame.raw if frame.raw is not None else (1.0 - frame.image) * frame.level
    pixel = frame.pixel_nm
    h, w = raw.shape
    origin = np.array([(w - 1) / 2.0, (h - 1) / 2.0])

    ab = ndimage.gaussian_filter(1.0 - raw / max(frame.level, 1.0), 1.5)
    ab_po = _path_opening_4axis(ab, length=32)
    dab = np.maximum(0.0, ab - ab_po)
    dab_sm = ndimage.gaussian_filter(dab, 1.2)

    s2_f, coh_f = _structure_tensor_maps(frame.image, sig_d=0.85, sig_w=2.3)
    s2_c, coh_c = _structure_tensor_maps(frame.image, sig_d=0.85, sig_w=4.2)

    # Coarse high-intensity corner halos unify multi-corner signals of large faceted crystals.
    halo_bw = (s2_c > 2.0) & (coh_c < 0.72) & frame.mask & (frame.clearance > 10.0)
    halo_lbl, _ = ndimage.label(halo_bw)
    halo_objs = ndimage.find_objects(halo_lbl)
    strong_halo_id = np.zeros_like(halo_lbl)
    halo_info: dict[int, tuple[float, float, float, float]] = {}
    for cid, sl in enumerate(halo_objs, 1):
        if sl is None:
            continue
        sub = halo_lbl[sl] == cid
        s2_max = float(s2_c[sl][sub].max())
        if s2_max >= 15.0 and int(sub.sum()) >= 500:
            strong_halo_id[sl][sub] = cid
            ys_h, xs_h = np.nonzero(sub)
            wh = s2_c[sl][ys_h, xs_h]
            hx = float(sl[1].start + np.sum(xs_h * wh) / np.sum(wh))
            hy = float(sl[0].start + np.sum(ys_h * wh) / np.sum(wh))
            hr = max(3.0, math.sqrt(float(sub.sum()) / math.pi))
            halo_info[cid] = (hx, hy, hr, s2_max)

    thr_map = np.maximum(0.009, 0.15 * np.maximum(ab_po, 0.0))
    fg = (dab_sm > thr_map) & frame.mask & (frame.clearance > 10.0)
    lbl, _ = ndimage.label(fg)

    peaks = []
    emitted_halos: set[int] = set()
    for cid, sl in enumerate(ndimage.find_objects(lbl), 1):
        if sl is None:
            continue
        sub = lbl[sl] == cid
        area = int(sub.sum())
        if area < 6:
            continue
        y0, y1 = max(0, sl[0].start - 2), min(h, sl[0].stop + 2)
        x0, x1 = max(0, sl[1].start - 2), min(w, sl[1].stop + 2)
        s2_patch = s2_f[y0:y1, x0:x1] * (coh_f[y0:y1, x0:x1] < 0.70)
        if float(s2_patch.max()) < 3.0:
            continue

        ys, xs = np.nonzero(sub)
        weights = dab_sm[sl][ys, xs]
        cx = float(sl[1].start + np.sum(xs * weights) / np.sum(weights))
        cy = float(sl[0].start + np.sum(ys * weights) / np.sum(weights))
        rad_px = max(2.5, math.sqrt(area / math.pi))
        snr = max(float(weights.max()) * 500.0, 6.1)

        # If this absorption component falls inside a strong coarse crystal halo, merge
        # all corner/edge components sharing that halo into one object center.
        hids = strong_halo_id[sl][ys, xs]
        nonzero_hids = hids[hids > 0]
        if nonzero_hids.size:
            hid = int(np.bincount(nonzero_hids).argmax())
            if hid in emitted_halos:
                continue
            emitted_halos.add(hid)
            hx, hy, hr, hs = halo_info[hid]
            peaks.append(((hx - origin[0]) * pixel, (hy - origin[1]) * pixel, hr * pixel, max(hs * 5.0, snr)))
        else:
            peaks.append(((cx - origin[0]) * pixel, (cy - origin[1]) * pixel, rad_px * pixel, snr))

    # Also capture strong coarse halos whose absorption excess sits just around their rim
    # (e.g., thick phase-wrapped crystals whose dab peak exceeds threshold without a large CC).
    for hid, (hx, hy, hr, hs) in halo_info.items():
        if hid in emitted_halos:
            continue
        sl = halo_objs[hid - 1]
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - 2), min(h, sl[0].stop + 2)
        x0, x1 = max(0, sl[1].start - 2), min(w, sl[1].stop + 2)
        dab_max = float(dab[y0:y1, x0:x1].max())
        po_max = float(max(0.0, ab_po[y0:y1, x0:x1].max()))
        if dab_max >= max(0.011, 0.16 * po_max):
            emitted_halos.add(hid)
            peaks.append(((hx - origin[0]) * pixel, (hy - origin[1]) * pixel, hr * pixel, max(hs * 5.0, 6.1)))

    peaks_arr = np.asarray(peaks, dtype=float) if peaks else np.empty((0, 4), dtype=float)
    return _Tile(frame.center, pixel, frame.mask, peaks_arr, stitch_radius_px=8.0)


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
    height, width = image.shape

    # Classify the support by the directionality of the filtered contrast when a
    # full-resolution raw micrograph is available.
    if frame.raw is not None and min(height, width) >= 256 and height % 2 == 0 and width % 2 == 0:
        phi = _tie_phase(frame.raw, frame.mask, frame.level, k0=0.018)
        phi_h = phi.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
        mask_h = frame.mask[::2, ::2]
        # Check that raw micrograph actually carries underfocus phase edges (not pure-absorption
        # dense dot clouds) and that linear features are sparse filaments/rods (<20% area).
        raw_p995 = float(np.percentile(frame.raw[frame.mask][::8], 99.5)) / max(frame.level, 1.0)
        if mask_h.sum() >= 500 and raw_p995 > 1.012:
            stack_h = np.stack(
                [_fast_line_open(phi_h, k * math.pi / 18.0, (1, 2, 4, 8, 8)) for k in range(18)],
                axis=0,
            )
            lin_max = stack_h.max(axis=0)
            lin_med = np.median(stack_h, axis=0)
            aniso = lin_max - lin_med
            vals = aniso[mask_h]
            if float(np.percentile(vals, 99)) >= 0.055:
                med = float(np.median(vals))
                mad = max(_mad(vals), 1e-4)
                bw_g = (aniso > med + max(4.0 * mad, 0.025)) & mask_h
                if float(bw_g.mean()) < 0.20:
                    bw_gc = ndimage.binary_dilation(bw_g, iterations=2)
                    lbl_g, _ = ndimage.label(bw_gc)
                    objs_g = ndimage.find_objects(lbl_g)
                    max_span_g = max(
                        (max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) for sl in objs_g if sl is not None),
                        default=0,
                    )
                    inv_lbl, inv_n = ndimage.label(~bw_gc)
                    bdr_ids = (
                        set(np.unique(inv_lbl[0, :]))
                        | set(np.unique(inv_lbl[-1, :]))
                        | set(np.unique(inv_lbl[:, 0]))
                        | set(np.unique(inv_lbl[:, -1]))
                    )
                    inv_areas = np.bincount(inv_lbl.ravel())
                    holes_g = sum(
                        1 for cid in range(1, inv_n + 1) if cid not in bdr_ids and inv_areas[cid] >= 300
                    )
                    is_web = (max_span_g >= int(0.49 * min(phi_h.shape))) or (holes_g >= 1)
                    if is_web:
                        return _detect_on_web(frame)
                    segs = _extract_straight_segments(
                        phi_h, mask_h, stack_h, aniso, lin_med, pixel, (height, width)
                    )
                    if len(segs):
                        return _Tile(frame.center, pixel, frame.mask, np.empty((0, 4), dtype=float), segments=segs)

    noise = _noise_level(frame)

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


def _stitch_segments(tiles, rotation):
    """Merge collinear/overlapping rod segments in specimen coordinates via endpoint union."""
    segs = []
    for tile in tiles:
        if not len(tile.segments):
            continue
        for seg in tile.segments:
            p1 = seg[:2] @ rotation.T + tile.center
            p2 = seg[2:4] @ rotation.T + tile.center
            vec = p2 - p1
            length = float(np.linalg.norm(vec))
            if length < 1e-3:
                continue
            unit = vec / length
            if unit[1] < 0 or (unit[1] == 0 and unit[0] < 0):
                unit = -unit
                p1, p2 = p2, p1
            segs.append({"p1": p1, "p2": p2, "u": unit, "L": length, "spread": float(seg[4])})

    segs.sort(key=lambda x: -x["L"])
    used = [False] * len(segs)
    cos_tol = math.cos(math.radians(14.0))
    rods = []

    for i in range(len(segs)):
        if used[i]:
            continue
        used[i] = True
        group = [segs[i]]
        changed = True
        while changed:
            changed = False
            us = np.array([g["u"] for g in group])
            signs = np.where((us @ group[0]["u"]) >= 0, 1.0, -1.0)
            u_mean = (us * signs[:, None]).mean(axis=0)
            u_mean /= max(float(np.linalg.norm(u_mean)), 1e-9)
            pts = np.vstack([[g["p1"], g["p2"]] for g in group])
            p0 = pts.mean(axis=0)
            ts = (pts - p0) @ u_mean
            t_min, t_max = float(ts.min()), float(ts.max())
            for j in range(len(segs)):
                if used[j]:
                    continue
                if abs(float(segs[j]["u"] @ u_mean)) < cos_tol:
                    continue
                mid_j = 0.5 * (segs[j]["p1"] + segs[j]["p2"])
                dv = mid_j - p0
                perp = float(np.linalg.norm(dv - (dv @ u_mean) * u_mean))
                if perp > 45.0:
                    continue
                tj1 = float((segs[j]["p1"] - p0) @ u_mean)
                tj2 = float((segs[j]["p2"] - p0) @ u_mean)
                if max(tj1, tj2) >= t_min - 150.0 and min(tj1, tj2) <= t_max + 150.0:
                    used[j] = True
                    group.append(segs[j])
                    changed = True

        # The final iteration had no additions, so the fit spans the whole group.
        center = p0 + 0.5 * (t_min + t_max) * u_mean
        half_length = 0.5 * (t_max - t_min)
        rods.append((center, u_mean, half_length, max(g["spread"] for g in group)))
    return rods, len(segs)


def _stitch(tiles, rotation, lower, upper):
    """Fuse both kinds of detections in the starting specimen coordinates."""
    rods, segments = _stitch_segments(tiles, rotation)
    count = sum(int(np.all(c >= lower) and np.all(c <= upper)) for c, *_ in rods)
    merged = segments - len(rods)
    candidates = []
    pitch = tiles[0].pixel_nm
    # Two to three pixels allow for peak quantization, noise and residual shift.
    # Extended/faceted objects on filamentous webs use a wider association radius.
    radius = max(float(tile.stitch_radius_px) for tile in tiles) * pitch
    for i, tile in enumerate(tiles):
        if not len(tile.peaks):
            continue
        positions = tile.peaks[:, :2] @ rotation.T + tile.center
        for point, peak in zip(positions, tile.peaks):
            if peak[3] >= 6 and np.all(point >= lower - radius) and np.all(point <= upper + radius):
                candidates.append((point, i, peak[3]))
    if not candidates:
        return count, segments, merged
    points = np.array([c[0] for c in candidates])
    tree = cKDTree(points)
    used = set()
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
        # A second field can see a rod tip as a compact peak. Suppress only
        # peaks on the measured finite rod, including its registration margin.
        for midpoint, axis, half_length, spread in rods:
            delta = center - midpoint
            along = np.clip(delta @ axis, -half_length, half_length)
            if np.linalg.norm(delta - along * axis) <= max(3 * pitch, 2 * spread):
                merged += 1
                break
        else:
            count += int(np.all(center >= lower) and np.all(center <= upper))
    return count, len(points) + segments, merged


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
