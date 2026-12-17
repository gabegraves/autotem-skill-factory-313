"""Find particles in a 6 um square using a registered 4-tile 14kx TEM mosaic."""

import math
from itertools import pairwise

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from scipy import fft
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": "Survey a registered 2x2 TEM mosaic for particles of given size and aspect.",
    "parameters": {},
}

_HALF_SIDE = 3000.0
_FULL_WELL = 240000.0  # BM-Ceta 1024px full-well counts
_TARGET_MAG = 14000.0
_STRONG_PEAK = 18.0
_REG_N = 512  # 512 -> 1024 zero-padded FFT: wrap-free & <0.5 nm precision


def _pad_spectrum(contrast):
    """Bandpass + 2x zero-padded rfft2 for wrap-free linear phase correlation."""
    band = ndi.gaussian_filter(contrast, 0.8) - ndi.gaussian_filter(contrast, 3.0)
    band -= band.mean()
    n = band.shape[0]
    return fft.rfft2(band, s=(2 * n, 2 * n))


def _linear_shift(spec_a, spec_b, n=_REG_N, max_frac=0.92, check_psr=False):
    """Unambiguous pixel displacement (x, y) from image a to image b."""
    cross = spec_a * spec_b.conj()
    power = np.abs(cross)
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
    raw_q = float(height / max(std, 1e-12))
    # Reject ambiguous low-SNR correlation floors via peak-to-sidelobe ratio, while
    # preserving strong cross-defocus / double-fringe matches (raw_q >= 18).
    if height <= 0.0:
        return shift, 0.0
    if check_psr and raw_q < _STRONG_PEAK:
        py, px_i = peak
        ys_ex = (np.arange(py - 7, py + 8) % m)[:, None]
        xs_ex = (np.arange(px_i - 7, px_i + 8) % m)[None, :]
        corr[ys_ex, xs_ex] = -np.inf
        sec = float(np.max(corr))
        if sec > 0.0 and height / sec < 1.22:
            return shift, 0.0
    return shift, raw_q


def _survey_contrast(raw):
    half = 0.25 * (raw[0::2, 0::2] + raw[0::2, 1::2] + raw[1::2, 0::2] + raw[1::2, 1::2])
    return 1.0 - half / float(np.median(half[::4, ::4]))


def _anchor_translation(anchor, tiles, pitch):
    """Map a defocused survey to the starting view. Estimate tile motion separately."""
    reference = _pad_spectrum(anchor)
    spectra = [_pad_spectrum(tile) for tile in tiles]
    steps = [np.zeros(2)]
    for a, b in pairwise(spectra):
        shift, quality = _linear_shift(a, b)
        if quality < 6:
            raise ValueError("Insufficient overlap between survey tiles")
        steps.append(steps[-1] + shift)

    def consensus(ref, views, signs):
        matches = []
        for sign in signs:
            for tile, step in zip(views, steps):
                shift, q = _linear_shift(ref * sign, tile)
                matches.append((shift - step, q, sign))
        candidates = np.array([x for x, _, _ in matches])
        weights = np.array([q for _, q, _ in matches])
        polarity = np.array([s for _, _, s in matches])
        distance = np.linalg.norm(candidates[:, None] - candidates, axis=2)
        agreement = (distance < 3.0) & (polarity[:, None] == polarity)
        best = int(np.argmax(agreement @ weights))
        use = agreement[best] & (weights > 0)
        if not use.any():
            return candidates[best], polarity[best], np.zeros(1)
        return np.average(candidates[use], axis=0, weights=weights[use]), polarity[best], weights[use]

    first, sign, support = consensus(reference, spectra, (1, -1))
    if support.max() < _STRONG_PEAK:
        # On a sparse specimen a fringe may line up with either side of a bar.
        # Ask whether edge strength (regardless of polarity) gives stronger
        # evidence, with at least two distinct views agreeing on the offset.
        magnitude = _pad_spectrum(np.abs(anchor))
        views = [_pad_spectrum(np.abs(tile)) for tile in tiles]
        other, _, evidence = consensus(magnitude, views, (1,))
        if len(evidence) >= 2 and evidence.sum() > support.sum():
            first, support = other, evidence
    if support.max() < 6 and len(support) < 2:
        raise ValueError("No survey tile registered to the reference")
    return reference * sign, (np.array(steps) + first) * pitch, spectra


def _register_linear(spectra, centers, spec, predicted, pixel, n=_REG_N):
    travel = (predicted - centers) / pixel
    overlap = np.prod(np.maximum(0.0, 1.0 - np.abs(travel) / n), axis=1)
    max_err = 0.75 * n * pixel
    estimates = []
    for i in np.argsort(-overlap):
        if overlap[i] <= 0.05 and estimates:
            break
        delta, quality = _linear_shift(spectra[i], spec, n, check_psr=True)
        cand = centers[i] + delta * pixel
        if quality > 12.0 or (quality > 6.5 and np.linalg.norm(cand - predicted) < max_err):
            estimates.append((cand, quality))
            if len(estimates) == 2:
                break
    if not estimates:
        return None
    best, _ = max(estimates, key=lambda pair: pair[1])
    consistent = [(p, q) for p, q in estimates if np.linalg.norm(p - best) < 3.0 * pixel]
    points, weights = zip(*consistent)
    return np.average(points, weights=weights, axis=0)


def _resample_anchor(anc_raw, px_anc, px_target, n_out=_REG_N):
    """Resample anchor contrast onto an n_out x n_out grid with exact zero-center alignment."""
    med = float(np.median(anc_raw[::4, ::4]))
    c_anc = 1.0 - anc_raw / med
    n_in = c_anc.shape[0]
    scale = px_target / px_anc
    if scale > 1.3:
        c_anc = ndi.gaussian_filter(c_anc, 0.45 * scale)
    c_in = 0.5 * (n_in - 1)
    c_out = 0.5 * (n_out - 1)
    offset = c_in - scale * c_out
    rs = ndi.affine_transform(
        c_anc,
        matrix=np.array([scale, scale], dtype=np.float64),
        offset=np.array([offset, offset], dtype=np.float64),
        output_shape=(n_out, n_out),
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)
    half_valid = 0.5 * (n_in - 2) / scale
    coords = np.arange(n_out, dtype=np.float32) - c_out
    dist_edge = half_valid - np.abs(coords)
    w1d = np.clip(dist_edge / 12.0, 0.0, 1.0)
    win = np.sin(0.5 * math.pi * w1d) ** 2
    rs *= win[:, None] * win[None, :]
    return rs


def _fast_gauss_05(img):
    """Exact separable 3-tap Gaussian blur for sigma=0.5 (captures 99.97% of kernel mass)."""
    w1 = math.exp(-2.0)
    s = 1.0 + 2.0 * w1
    w0 = 1.0 / s
    w1 /= s
    tmp = np.empty_like(img)
    tmp[1:-1, :] = w0 * img[1:-1, :] + w1 * (img[:-2, :] + img[2:, :])
    tmp[0, :] = (w0 + w1) * img[0, :] + w1 * img[1, :]
    tmp[-1, :] = (w0 + w1) * img[-1, :] + w1 * img[-2, :]
    out = np.empty_like(img)
    out[:, 1:-1] = w0 * tmp[:, 1:-1] + w1 * (tmp[:, :-2] + tmp[:, 2:])
    out[:, 0] = (w0 + w1) * tmp[:, 0] + w1 * tmp[:, 1]
    out[:, -1] = (w0 + w1) * tmp[:, -1] + w1 * tmp[:, -2]
    return out


def _fast_close_and_fill(mask, max_hole_px=1800):
    """4-connected binary closing followed by size-bounded label-based hole filling.
    Bounding filled hole area prevents enclosed lacey/holey carbon holes from swallowing
    particles into giant support-film blobs."""
    dil = mask.copy()
    dil[1:, :] |= mask[:-1, :]
    dil[:-1, :] |= mask[1:, :]
    dil[:, 1:] |= mask[:, :-1]
    dil[:, :-1] |= mask[:, 1:]
    clo = dil.copy()
    clo[1:, :] &= dil[:-1, :]
    clo[:-1, :] &= dil[1:, :]
    clo[:, 1:] &= dil[:, :-1]
    clo[:, :-1] &= dil[:, 1:]
    bg_lbl, n_bg = ndi.label(~clo)
    if n_bg == 0:
        return clo
    bg_cnt = np.bincount(bg_lbl.ravel(), minlength=n_bg + 1)
    is_out = bg_cnt > max_hole_px
    is_out[bg_lbl[0, :]] = True
    is_out[bg_lbl[-1, :]] = True
    is_out[bg_lbl[:, 0]] = True
    is_out[bg_lbl[:, -1]] = True
    is_out[0] = False
    return ~is_out[bg_lbl]


def _close_and_fill_r2(mask, max_hole_px=2500):
    """2-px 8-connected closing + size-bounded hole fill to bridge narrow strand-crossing
    gaps in hollow Fresnel-rimmed particles (cubes, platelets) without inflating size."""
    s3 = np.ones((3, 3), dtype=bool)
    dil = ndi.binary_dilation(mask, structure=s3, iterations=2)
    bg_lbl, n_bg = ndi.label(~dil)
    if n_bg > 0:
        bg_cnt = np.bincount(bg_lbl.ravel(), minlength=n_bg + 1)
        is_out = bg_cnt > max_hole_px
        is_out[bg_lbl[0, :]] = True
        is_out[bg_lbl[-1, :]] = True
        is_out[bg_lbl[:, 0]] = True
        is_out[bg_lbl[:, -1]] = True
        is_out[0] = False
        filled = ~is_out[bg_lbl]
    else:
        filled = dil
    return ndi.binary_erosion(filled, structure=s3, iterations=2)


def _detect_support_web(fine, noise):
    """Detect long/curved/border-touching support-film edge networks (lacey/holey carbon)
    without flagging isolated particles or straight thin rods/needles."""
    h, w = fine.shape
    edge_mask = (fine > 4.5 * noise) | (fine < -4.5 * noise)
    lbl, n_lbl = ndi.label(edge_mask, structure=np.ones((3, 3)))
    if n_lbl == 0:
        return np.zeros((h, w), dtype=bool)
    cnt = np.bincount(lbl.ravel(), minlength=n_lbl + 1)
    y_all, x_all = np.nonzero(lbl)
    lid = lbl[y_all, x_all]
    xmin = np.full(n_lbl + 1, w, dtype=np.int32)
    xmax = np.full(n_lbl + 1, -1, dtype=np.int32)
    ymin = np.full(n_lbl + 1, h, dtype=np.int32)
    ymax = np.full(n_lbl + 1, -1, dtype=np.int32)
    np.minimum.at(xmin, lid, x_all)
    np.maximum.at(xmax, lid, x_all)
    np.minimum.at(ymin, lid, y_all)
    np.maximum.at(ymax, lid, y_all)
    span_x = xmax - xmin + 1
    span_y = ymax - ymin + 1
    touches_border = (xmin <= 2) | (ymin <= 2) | (xmax >= w - 3) | (ymax >= h - 3)

    is_web = np.zeros(n_lbl + 1, dtype=bool)
    big = cnt > 2800
    is_web |= big
    is_web |= (cnt >= 250) & touches_border & (np.maximum(span_x, span_y) > 90)
    is_web |= (cnt >= 250) & (span_x > 60) & (span_y > 60) & (cnt < 0.25 * span_x * span_y)
    is_web[0] = False

    # Keep straight thin rods/needles out of the web mask via PCA minor-axis check.
    for i in np.nonzero(is_web & (cnt <= 3000))[0]:
        m = lid == i
        xs = x_all[m].astype(np.float64)
        ys = y_all[m].astype(np.float64)
        mx_i, my_i = xs.mean(), ys.mean()
        sxx = float(np.mean((xs - mx_i) ** 2))
        syy = float(np.mean((ys - my_i) ** 2))
        sxy = float(np.mean((xs - mx_i) * (ys - my_i)))
        tr = 0.5 * (sxx + syy)
        rad = math.hypot(0.5 * (sxx - syy), sxy)
        if math.sqrt(max(12.0 * (tr - rad) + 1.0, 1.0)) < 18.0:
            is_web[i] = False
    return is_web[lbl]


def _subtract_support_strands(fine, web_mask):
    """Curvature-following ridge-locked streamline-tangent median subtraction on web pixels.
    Cancels smooth 1D support-film Fresnel fringes while preserving compact particles on strands."""
    h, w = fine.shape
    roi = ndi.binary_dilation(web_mask, iterations=6)
    ys, xs = np.nonzero(roi)
    if len(ys) == 0:
        return fine.copy(), np.zeros_like(fine)

    sm = ndi.gaussian_filter(fine, 1.8)
    gy, gx = np.gradient(sm)
    jxx = ndi.gaussian_filter(gx * gx, 8.0)
    jyy = ndi.gaussian_filter(gy * gy, 8.0)
    jxy = ndi.gaussian_filter(gx * gy, 8.0)
    theta_g = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tx_map = (-np.sin(theta_g)).astype(np.float32)
    ty_map = np.cos(theta_g).astype(np.float32)

    v0 = fine[ys, xs]
    x0 = xs.astype(np.float32)
    y0 = ys.astype(np.float32)
    tx0 = tx_map[ys, xs]
    ty0 = ty_map[ys, xs]
    w_lim = float(w) - 1.001
    h_lim = float(h) - 1.001

    def sample_bilinear(cx, cy):
        cx = np.clip(cx, 0.0, w_lim)
        cy = np.clip(cy, 0.0, h_lim)
        ix = cx.astype(np.int32)
        iy = cy.astype(np.int32)
        fx = cx - ix
        fy = cy - iy
        ix1 = ix + 1
        iy1 = iy + 1
        return (
            (1.0 - fx) * (1.0 - fy) * fine[iy, ix]
            + fx * (1.0 - fy) * fine[iy, ix1]
            + (1.0 - fx) * fy * fine[iy1, ix]
            + fx * fy * fine[iy1, ix1]
        )

    samples = []
    for sign in (-1.0, 1.0):
        cx = x0.copy()
        cy = y0.copy()
        dx = sign * tx0
        dy = sign * ty0
        for s in range(1, 13):
            cx = np.clip(cx + 3.5 * dx, 0.0, w_lim)
            cy = np.clip(cy + 3.5 * dy, 0.0, h_lim)
            ix = cx.astype(np.int32)
            iy = cy.astype(np.int32)
            ntx = tx_map[iy, ix]
            nty = ty_map[iy, ix]
            flip = np.where(ntx * dx + nty * dy < 0.0, -1.0, 1.0).astype(np.float32)
            dx = ntx * flip
            dy = nty * flip
            if s >= 3:
                nx, ny = -dy, dx
                best_val = sample_bilinear(cx, cy)
                best_diff = np.abs(best_val - v0)
                for dp in (-1.8, -0.9, 0.9, 1.8):
                    cand = sample_bilinear(cx + dp * nx, cy + dp * ny)
                    diff = np.abs(cand - v0)
                    better = diff < best_diff
                    best_val = np.where(better, cand, best_val)
                    best_diff = np.where(better, diff, best_diff)
                samples.append(best_val)

    bg_vals = np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
    clean = fine.copy()
    clean[ys, xs] = v0 - bg_vals
    bg_map = np.zeros_like(fine)
    bg_map[ys, xs] = bg_vals
    return clean, bg_map


def _extract_components(
    fine,
    mask,
    noise,
    pixel,
    fmax_mult=8.0,
    min_fill=0.60,
    max_ratio=None,
    bg_map=None,
    min_fmax_bg_ratio=0.0,
    min_bright_moat_mult=0.0,
):
    """Vectorized shape and sub-pixel diameter measurement from a binary candidate mask."""
    labels, n_lbl = ndi.label(mask, structure=np.ones((3, 3)))
    if n_lbl == 0:
        return np.empty((0, 4), dtype=np.float64)

    n = fine.shape[0]
    y_all, x_all = np.nonzero(labels)
    lid = labels[y_all, x_all]
    xf = x_all.astype(np.float64)
    yf = y_all.astype(np.float64)

    cnt = np.bincount(lid, minlength=n_lbl + 1)
    safe_cnt = np.maximum(cnt, 1)
    mx = np.bincount(lid, weights=xf, minlength=n_lbl + 1) / safe_cnt
    my = np.bincount(lid, weights=yf, minlength=n_lbl + 1) / safe_cnt
    sxx = np.bincount(lid, weights=xf * xf, minlength=n_lbl + 1) / safe_cnt - mx * mx
    syy = np.bincount(lid, weights=yf * yf, minlength=n_lbl + 1) / safe_cnt - my * my
    sxy = np.bincount(lid, weights=xf * yf, minlength=n_lbl + 1) / safe_cnt - mx * my

    fmax = np.full(n_lbl + 1, -np.inf, dtype=np.float32)
    np.maximum.at(fmax, lid, fine[y_all, x_all])

    xmin = np.full(n_lbl + 1, n, dtype=np.int32)
    xmax = np.full(n_lbl + 1, -1, dtype=np.int32)
    ymin = np.full(n_lbl + 1, n, dtype=np.int32)
    ymax = np.full(n_lbl + 1, -1, dtype=np.int32)
    np.minimum.at(xmin, lid, x_all)
    np.maximum.at(xmax, lid, x_all)
    np.minimum.at(ymin, lid, y_all)
    np.maximum.at(ymax, lid, y_all)

    tr = 0.5 * (sxx + syy)
    rad = np.hypot(0.5 * (sxx - syy), sxy)
    w = np.sqrt(np.maximum(12.0 * (tr - rad) + 1.0, 1.0))
    l = np.sqrt(np.maximum(12.0 * (tr + rad) + 1.0, 1.0))
    ratio_all = l / w

    keep = (
        (cnt >= 3)
        & (xmin >= 3) & (ymin >= 3)
        & (xmax < n - 3) & (ymax < n - 3)
        & (fmax >= fmax_mult * noise)
        & (cnt >= min_fill * w * l)
    )
    if max_ratio is not None:
        keep &= ratio_all <= max_ratio
    if bg_map is not None and min_fmax_bg_ratio > 0.0:
        bg_abs_max = np.zeros(n_lbl + 1, dtype=np.float32)
        np.maximum.at(bg_abs_max, lid, np.abs(bg_map[y_all, x_all]))
        keep &= (fmax >= min_fmax_bg_ratio * bg_abs_max) | (cnt >= 25)
    keep[0] = False
    ids = np.nonzero(keep)[0]
    if len(ids) == 0:
        return np.empty((0, 4), dtype=np.float64)

    icx = np.clip(np.round(mx[ids]).astype(np.int32), 0, n - 1)
    icy = np.clip(np.round(my[ids]).astype(np.int32), 0, n - 1)
    solid = np.clip(fine[icy, icx] / np.maximum(fmax[ids], 1e-6), 0.0, 0.8)

    # Measure outer bright Fresnel moat depth for web-candidate verification and solid-core sizing.
    need_brt = (min_bright_moat_mult > 0.0) | ((solid > 0.28) & (cnt[ids] >= 9))
    brt_depth = np.zeros(len(ids), dtype=np.float32)
    for k in np.nonzero(need_brt)[0]:
        lbl = int(ids[k])
        y0 = max(0, int(ymin[lbl]) - 2)
        y1 = min(n, int(ymax[lbl]) + 3)
        x0 = max(0, int(xmin[lbl]) - 2)
        x1 = min(n, int(xmax[lbl]) + 3)
        brt_depth[k] = float(-fine[y0:y1, x0:x1].min())

    if min_bright_moat_mult > 0.0:
        ok_b = brt_depth >= min_bright_moat_mult * noise
        ids = ids[ok_b]
        solid = solid[ok_b]
        brt_depth = brt_depth[ok_b]
        if len(ids) == 0:
            return np.empty((0, 4), dtype=np.float64)

    ratio = ratio_all[ids]
    # Hollow Fresnel-rimmed particles inflate their dark rim by ~0.6 px; solid high-contrast
    # particles with a deep outer bright moat have their threshold contour pulled inward.
    moat_excess = np.clip((brt_depth - 0.13) / 0.10, 0.0, 1.0)
    solid_excess = np.clip((solid - 0.28) / 0.25, 0.0, 1.0)
    size_gate = np.clip((cnt[ids] - 8.0) / 6.0, 0.0, 1.0)
    shrink = 0.60 - 0.55 * moat_excess * solid_excess * size_gate
    diam = np.maximum(0.5, np.sqrt(4.0 * cnt[ids] / math.pi) - shrink)

    rod_idx = np.nonzero(ratio >= 2.0)[0]
    if len(rod_idx):
        inv_3n = 1.0 / (3.0 * noise)
        t_lo = 3.0 * noise
        for k in rod_idx:
            lbl = int(ids[k])
            y0, y1 = int(ymin[lbl]) - 1, int(ymax[lbl]) + 2
            x0, x1 = int(xmin[lbl]) - 1, int(xmax[lbl]) + 2
            sub_in = labels[y0:y1, x0:x1] == lbl
            pad = sub_in.copy()
            pad[1:, :] |= sub_in[:-1, :]
            pad[:-1, :] |= sub_in[1:, :]
            pad[:, 1:] |= sub_in[:, :-1]
            pad[:, :-1] |= sub_in[:, 1:]
            fpad = fine[y0:y1, x0:x1]
            soft = np.clip((fpad - t_lo) * inv_3n, 0.0, 1.0)
            soft = np.where(sub_in, np.maximum(soft, 0.5), soft)
            w_eff = float(soft[pad].sum()) / max(float(l[lbl]), 1.0)
            diam[k] = max(0.5, 1.15 * w_eff - 0.15)

    half_n = 0.5 * (n - 1)
    return np.column_stack((
        (mx[ids] - half_n) * pixel,
        (my[ids] - half_n) * pixel,
        diam * pixel,
        ratio,
    ))


def _refit_rims(fine, points, pixel, noise):
    """Measure a compact particle on the original frame, before strand subtraction.

    A narrow carbon strand can split an otherwise closed rim. Using the area
    and elongation of one remaining fragment underestimates the particle size.
    For small, resolved objects, fit the signed dark-to-bright transition on
    radial profiles. The first angular harmonic gives the center error. The
    second estimates elongation. Only replace a measurement with an outline
    supported from nearly every direction.
    """
    radius = points[:, 2] / (2 * pixel)
    ids = np.flatnonzero((radius >= 1.5) & (radius < 5))
    if not len(ids):
        return points
    angle = np.arange(32) * (2 * math.pi / 32)
    ux, uy = np.cos(angle), np.sin(angle)
    half = 0.5 * (fine.shape[0] - 1)
    center = points[ids, :2] / pixel + half
    # The longer axis is a better starting radius for an incomplete disk.
    estimate = radius[ids] * np.sqrt(points[ids, 3])
    sample = np.arange(-0.5, 9.01, 0.25)
    mid = (sample[:-7] + sample[7:]) / 2
    for width in (1.4, 1.0):
        x = center[:, 0, None, None] + sample[:, None] * ux
        y = center[:, 1, None, None] + sample[:, None] * uy
        profile = ndi.map_coordinates(fine, [y, x], order=1, mode="nearest")
        edge = profile[:, :-7] - profile[:, 7:]
        prior = np.exp(-0.5 * ((mid - estimate[:, None]) / width) ** 2)
        # Bound the influence of a strong carbon edge crossing a faint rim.
        evidence = edge / (np.abs(edge) + 12 * noise)
        peak = (evidence * prior[:, :, None]).argmax(axis=1)
        good = np.take_along_axis(edge, peak[:, None, :], axis=1)[:, 0] > 12 * noise
        weights = good / np.maximum(good.sum(axis=1, keepdims=True), 1)
        distances = mid[peak]
        estimate = np.sum(distances * weights, axis=1)
        residual = (distances - estimate[:, None]) * weights
        correction = 2 * np.column_stack((residual @ ux, residual @ uy))
        center += np.clip(correction, -1, 1)

    amplitude = 2 * np.hypot(residual @ np.cos(2 * angle), residual @ np.sin(2 * angle))
    strong = (good.mean(axis=1) >= 0.90) & (estimate > 1.5)
    strong &= (estimate < 1.9 * radius[ids] + 1) & (estimate > amplitude)
    chosen = ids[strong]
    fitted = points.copy()
    fitted[chosen, :2] = (center[strong] - half) * pixel
    fitted[chosen, 2] = 2 * estimate[strong] * pixel
    fitted[chosen, 3] = (estimate[strong] + amplitude[strong]) / (estimate[strong] - amplitude[strong])
    return fitted


def _closed_rims(fine, points, pixel, noise):
    """Reject strand crossings that resemble a particle after background removal.

    Probe the original image across the inferred perimeter. A compact particle
    usually has a dark interior edge and a bright exterior fringe on most rays.
    The ±1.5 pixel search accommodates noncircular outlines and sampling error.
    """
    if not len(points):
        return points
    angle = np.arange(48) * (math.pi / 24.0)
    rx, ry = np.cos(angle), np.sin(angle)
    offsets = np.linspace(-1.5, 1.5, 9)[:, None]
    center = 0.5 * (fine.shape[0] - 1)
    keep = []
    for x, y, diameter, _ in points:
        radius = diameter / (2 * pixel)
        if radius < 2:
            # No resolved interior. Keep the small-object contrast test.
            keep.append(True)
            continue
        radii = radius + offsets
        cx, cy = center + x / pixel, center + y / pixel
        inner = ndi.map_coordinates(fine, [cy + (radii - 0.55) * ry, cx + (radii - 0.55) * rx], order=1)
        outer = ndi.map_coordinates(fine, [cy + (radii + 1.25) * ry, cx + (radii + 1.25) * rx], order=1)
        strength = np.max(inner - outer, axis=0)
        keep.append(np.mean(strength > 12 * noise) >= 0.75)
    return _refit_rims(fine, points[keep], pixel, noise)


def _rod_edges(profile, step, half_extent, margin):
    # Find the dark-to-bright transition on each side of a projected bar.
    offsets = (np.arange(len(profile)) - (len(profile) - 1) / 2) * step
    span = round(1.5 / step)
    distances = 0.5 * (offsets[:-span] + offsets[span:])
    response = profile[:-span] - profile[span:]
    allowed = (distances > max(0.4, half_extent - margin)) & (distances < half_extent + margin)
    if not allowed.any():
        return 0.0, 0.0
    right = np.where(allowed, response, -np.inf)
    left = np.where(allowed, -response[::-1], -np.inf)
    # The discrete maximum is biased toward the inside on a flat peak.
    def location(edge):
        i = edge.argmax()
        if i == 0 or i == len(edge) - 1:
            return distances[i]
        a, b, c = edge[i - 1:i + 2]
        if not np.isfinite(a + c) or 2 * b <= a + c:
            return distances[i]
        return distances[i] + 0.5 * step * (c - a) / (2 * b - a - c)

    return location(right) + location(left), min(right.max(), left.max())


def _web_rods(fine, clean, pixel, noise):
    """Validate both ends of a rod against the original camera image.

    Carbon can leave a long straight piece after subtraction. It has two
    parallel sides, but the strand continues beyond the proposed endpoints.
    """
    labels, _ = ndi.label(ndi.gaussian_filter(clean, 1.1) > 8 * noise, np.ones((3, 3)))
    points = []
    for index, box in enumerate(ndi.find_objects(labels), 1):
        if max(s.stop - s.start for s in box) < 7:
            continue
        y, x = np.nonzero(labels[box] == index)
        if len(x) < 14 or any(s.start < 3 or s.stop > fine.shape[0] - 3 for s in box):
            continue
        xy = np.column_stack((x + box[1].start, y + box[0].start))
        center = xy.mean(axis=0)
        centered = xy - center
        values, axes = np.linalg.eigh(centered.T @ centered / len(xy))
        width, length = np.sqrt(12 * values + 1)
        if width < 1.9 or length < max(10, 2.4 * width) or len(xy) < 0.6 * length * width:
            continue
        tx, ty = axes[:, 1]

        # Median profiles suppress a crossing or a speck on one side.
        cross = np.arange(-math.ceil(width / 2 + 3), math.ceil(width / 2 + 3) + 0.01, 0.25)
        along = np.linspace(-0.34 * length, 0.34 * length, 19)[:, None]
        strip = ndi.map_coordinates(fine, (
            center[1] + ty * along + tx * cross, center[0] + tx * along - ty * cross
        ), order=1)
        span, side = _rod_edges(np.median(strip, axis=0), 0.25, width / 2, 2.0)
        if side < 12 * noise or span < 1.5:
            continue
        reach = math.ceil(length / 2 + max(3, width / 2) + 6)
        along = np.arange(-reach, reach + 0.01, 0.5)[:, None]
        cross = np.linspace(-0.3 * span, 0.3 * span, 7)
        strip = ndi.map_coordinates(fine, (
            center[1] + ty * along + tx * cross, center[0] + tx * along - ty * cross
        ), order=1)
        extent, tip = _rod_edges(np.median(strip, axis=1), 0.5, length / 2, max(3, width / 2))
        if tip < max(12 * noise, side / 2):
            continue
        axis = np.abs(along[:, 0]) - 0.5 * extent
        outside = (axis >= 2) & (axis <= 6)
        if np.mean(np.abs(strip[outside])) > side / 3:
            continue
        ratio = extent / span
        if ratio >= 2:
            dx, dy = (center - (fine.shape[0] - 1) / 2) * pixel
            points.append((dx, dy, span * pixel, ratio))
    return np.asarray(points, dtype=np.float64).reshape((-1, 4))


def _particles(raw, pixel, *, rod_query=False):
    """Two-path Fresnel segmentation: direct size-bounded fill plus support-strand subtraction."""
    med = float(np.median(raw[::4, ::4]))
    contrast = 1.0 - raw / med
    fine = _fast_gauss_05(contrast)
    lo, hi = np.percentile(fine[::4, ::4], [16, 84])
    noise = (hi - lo) / 2.0
    if noise <= 0.0:
        return np.empty((0, 4), dtype=np.float64)

    mask1 = _fast_close_and_fill(fine > 4.5 * noise, max_hole_px=1800)
    pts1 = _extract_components(fine, mask1, noise, pixel, fmax_mult=8.0, min_fill=0.60)

    web_mask = _detect_support_web(fine, noise)
    if int(web_mask.sum()) < 6000:
        return pts1

    clean, bg_map = _subtract_support_strands(fine, web_mask)
    # Sparse hole edges leave most rods isolated. A dense strand network
    # joins them to the film, so measure finite lengths on the original image.
    if rod_query and web_mask.mean() >= 0.03:
        return _web_rods(fine, clean, pixel, noise)
    web_roi = ndi.binary_dilation(web_mask, iterations=6)
    bg_local_mag = ndi.maximum_filter(np.abs(bg_map), size=3)
    raw_m2 = (clean > np.maximum(5.5 * noise, 0.50 * bg_local_mag)) & web_roi

    # Small compact particles (1-px close) and larger hollow shells/platelets (2-px close).
    mask2_s = _fast_close_and_fill(raw_m2, max_hole_px=1800)
    pts2_a = _extract_components(
        clean, mask2_s, noise, pixel,
        fmax_mult=10.0, min_fill=0.55, max_ratio=2.0,
        bg_map=bg_local_mag, min_fmax_bg_ratio=0.70, min_bright_moat_mult=5.0,
    )
    mask2_b = _close_and_fill_r2(raw_m2, max_hole_px=2500)
    pts2_b = _extract_components(
        clean, mask2_b, noise, pixel,
        fmax_mult=12.0, min_fill=0.52, max_ratio=2.0,
        bg_map=bg_local_mag, min_fmax_bg_ratio=0.70, min_bright_moat_mult=6.0,
    )
    if len(pts2_b):
        pts2_b = pts2_b[pts2_b[:, 2] >= 22.0]

    if len(pts2_b) and len(pts2_a):
        tb = cKDTree(pts2_b[:, :2])
        da, ia = tb.query(pts2_a[:, :2])
        keep_a = da > np.maximum(2.0 * pixel, 0.55 * pts2_b[ia, 2])
        pts2 = np.vstack((pts2_b, pts2_a[keep_a])) if keep_a.any() else pts2_b
    else:
        pts2 = pts2_b if len(pts2_b) else pts2_a

    pts2 = _closed_rims(fine, pts2, pixel, noise)
    if len(pts2) == 0:
        return pts1
    if len(pts1) == 0:
        return pts2
    tree = cKDTree(pts1[:, :2])
    dists, _ = tree.query(pts2[:, :2])
    keep2 = dists > np.maximum(2.0 * pixel, 0.40 * pts2[:, 2])
    return np.vstack((pts1, pts2[keep2])) if keep2.any() else pts1


def _select(tiles, centers, rotation, origin, pixel, size_nm, aspect):
    nonempty = [
        np.column_stack(((tile[:, :2] + center) @ rotation.T, tile[:, 2:]))
        for tile, center in zip(tiles, centers)
        if len(tile) > 0
    ]
    if not nonempty:
        return []
    rows = np.concatenate(nonempty)
    rods = rows[:, 3] >= 2.0
    if rods.any():
        projected = rows[rods, 3]
        broadside = np.percentile(projected, 75)
        estimated = (projected + np.maximum(projected, broadside)) / 2.0
        rows[rods, 2] *= np.cbrt(1.5 * estimated)

    # Pre-filter outside a generous envelope before KDTree deduplication.
    env = (
        (np.abs(rows[:, 0]) <= _HALF_SIDE + 150.0)
        & (np.abs(rows[:, 1]) <= _HALF_SIDE + 150.0)
        & (rows[:, 2] >= 0.5 * size_nm[0])
        & (rows[:, 2] <= 1.8 * size_nm[1])
    )
    rows = rows[env]
    if len(rows) == 0:
        return []

    tree = cKDTree(rows[:, :2])
    used = np.zeros(len(rows), dtype=bool)
    found = []
    for i, row in enumerate(rows):
        if used[i]:
            continue
        group = tree.query_ball_point(row[:2], max(2.0 * pixel, 0.25 * row[2]))
        used[group] = True
        x, y, diameter, ratio = np.median(rows[group], axis=0)
        if (max(abs(x), abs(y)) <= _HALF_SIDE
                and size_nm[0] <= diameter <= size_nm[1]
                and aspect[0] <= ratio <= aspect[1]):
            found.append((origin + [x, y]).tolist())
    return found


def run(microscope, **params):
    stage = microscope.specimen.stage
    optics = microscope.optics
    focus = optics.focusing.tem
    start = stage.position
    origin = np.array([start.x, start.y], dtype=np.float64) * 1e9
    orig_intensity = optics.intensity
    orig_defocus = focus.defocus
    orig_mag = optics.magnification.value

    mags = list(optics.magnification.available_values)
    survey_mag = min(mags, key=lambda v: abs(math.log(v.nominal / _TARGET_MAG)))

    def move(delta):
        stage.relative_move(StagePosition(x=float(delta[0] * 1e-9), y=float(delta[1] * 1e-9)))

    try:
        # 1. Single 512px anchor at starting mag AND starting defocus (orig_defocus)
        # so the coordinate frame matches prepare()'s reference view even when
        # carried-over beam tilt would shift the image under defocus.
        anc_raw = None
        px_anc = None
        anc_intensity = orig_intensity
        anc_level = 0.0
        for chg in (0.12, 0.20, 0.30, -0.15, -0.25):
            cand_i = float(np.clip(orig_intensity + chg, 0.005, 0.995))
            optics.intensity = cand_i
            img = microscope.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.3)
            raw = np.asarray(img.data, dtype=np.float32)
            low, level = np.percentile(raw[::4, ::4], [1, 50])
            if level > 0 and low > 0.5 * level:
                anc_raw = raw
                px_anc = img.metadata.binary_result.pixel_size.x * 1e9
                anc_intensity = cand_i
                anc_level = float(level)
                break
        if anc_raw is None:
            raise ValueError("Could not illuminate anchor frame")

        # Underfocus matched to ~4.3 nm pixel size keeps Fresnel rims continuous (~1.5 px).
        focus.defocus = -15e-6

        # 2. Switch to ~14,000x survey magnification for 2x2 coverage (4 tiles total).
        optics.magnification.value = survey_mag
        # Reuse at least the illuminated anchor spread to avoid beam-edge retries after carryover.
        optics.intensity = max(float(np.clip(orig_intensity + 0.16, 0.005, 0.995)), anc_intensity)
        # Preserve photon counts when wider beam spread lowers flux (e.g. off-axis carryover).
        dose = 2.0 if anc_level >= 35000.0 else float(np.clip(2.0 * (40000.0 / max(anc_level, 2000.0)), 2.0, 8.0))

        def acq_tile():
            img = microscope.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, dose)
            raw = np.asarray(img.data, dtype=np.float32)
            px = img.metadata.binary_result.pixel_size.x * 1e9
            return raw, px

        def extra_tile():
            raw, _ = acq_tile()
            return raw, _pad_spectrum(_survey_contrast(raw))

        anc_span = px_anc * anc_raw.shape[0]
        span_est = anc_span * (orig_mag.nominal / survey_mag.nominal)
        s_cmd = min(1760.0, 0.40 * span_est)
        step_cmd = 2.0 * s_cmd

        # Tile 1 at (-s, -s)
        move((-s_cmd, -s_cmd))
        r1, px = acq_tile()
        low, level = np.percentile(r1[::4, ::4], [1, 50])
        if not (level > 0 and low > 0.5 * level):
            for chg in (0.20, 0.30, 0.12, -0.20):
                optics.intensity = float(np.clip(orig_intensity + chg, 0.005, 0.995))
                r1, px = acq_tile()
                low, level = np.percentile(r1[::4, ::4], [1, 50])
                if level > 0 and low > 0.5 * level:
                    break
        if level > 0.7 * _FULL_WELL:
            dose = float(np.clip(dose * 0.4 * _FULL_WELL / level, 0.005, 2.0))

        span = px * r1.shape[0]
        px_reg = 2.0 * px
        anchor = _resample_anchor(anc_raw, px_anc, px_reg)

        # Consecutive moves isolate the stage X and Y directions.
        move((step_cmd, 0.0))
        r2, _ = acq_tile()
        move((0.0, step_cmd))
        r3, _ = acq_tile()
        views = [_survey_contrast(r) for r in (r1, r2, r3)]
        s_anc, (c1, c2, c3), (s1, s2, s3) = _anchor_translation(anchor, views, px_reg)

        # Orthogonal camera<->stage rotation strictly from pure single-axis moves.
        vx = c2 - c1
        vy = c3 - c2
        vecs = np.array([vx, vy], dtype=np.float64)
        lens = np.linalg.norm(vecs, axis=1)
        u, _, vt = np.linalg.svd(vecs / lens[:, None])
        rotation = u @ vt
        gain_x = float(lens[0] / step_cmd)
        gain_y = float(lens[1] / step_cmd)
        gain_med = 0.5 * (gain_x + gain_y)

        # Tile 4 at (-s, +s): clamp backlash-deflated gain so tile 4 never overshoots overlap.
        c3_stage = c3 @ rotation.T
        t4_stage = np.array([-1600.0, 1600.0], dtype=np.float64)
        d4 = t4_stage - c3_stage
        eff_gx = float(np.clip(gain_x, 0.78, 1.25))
        eff_gy = float(np.clip(gain_y, 0.78, 1.25))
        eff_gmed = float(np.clip(gain_med, 0.78, 1.25))
        cmd4 = np.array([
            float(np.clip(1.15 * d4[0] / eff_gx, -0.95 * span, 0.95 * span)),
            float(np.clip(d4[1] / eff_gy, -0.75 * span, 0.75 * span)),
        ], dtype=np.float64)
        move(cmd4)
        r4, s4 = extra_tile()
        pred4 = t4_stage @ rotation
        ests = []
        for ref_s, ref_c in ((s3, c3), (s1, c1), (s_anc, np.zeros(2))):
            sh, q = _linear_shift(ref_s, s4, _REG_N, check_psr=True)
            cand4 = ref_c + sh * px_reg
            if q > 12.0 or (q > 6.5 and np.linalg.norm(cand4 - pred4) < 0.75 * span):
                ests.append((cand4, q))
        if not ests:
            move(-0.45 * cmd4)
            r4, s4 = extra_tile()
            for ref_s, ref_c in ((s3, c3), (s1, c1), (s_anc, np.zeros(2))):
                sh, q = _linear_shift(ref_s, s4, _REG_N)
                cand4 = ref_c + sh * px_reg
                if q > 6.5:
                    ests.append((cand4, q))
        if not ests:
            raise ValueError("Could not register tile 4")
        best_c4, _ = max(ests, key=lambda pair: pair[1])
        cons = [(p, q) for p, q in ests if np.linalg.norm(p - best_c4) < 8.0 * px]
        c4 = np.average([p for p, _ in cons], weights=[q for _, q in cons], axis=0)

        raws = [r1, r2, r3, r4]
        centers = [c1, c2, c3, c4]
        spectra = [s1, s2, s3, s4]

        # General coverage check: fill gaps only if >1.5% of ROI is uncovered.
        axis = np.linspace(-_HALF_SIDE, _HALF_SIDE, 61)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2) @ rotation
        stride = 0.72 * span
        for _ in range(4):
            tree = cKDTree(centers)
            dist, _ = tree.query(grid, p=np.inf)
            missing = grid[dist > span * 0.5 - 3.0 * px]
            if len(missing) <= int(0.015 * len(grid)):
                break
            gap = missing[int(np.argmin(np.linalg.norm(missing - centers[-1], axis=1)))]
            near = centers[int(tree.query(gap)[1])]
            target = near + np.clip(gap - near, -stride, stride)
            delta = target - centers[-1]
            cmd = (delta @ rotation.T) / eff_gmed
            move(cmd)
            rg, sg = extra_tile()
            cg = _register_linear(spectra, np.asarray(centers), sg, target, px_reg, _REG_N)
            if cg is None:
                move(-0.5 * cmd)
                rb, sb = extra_tile()
                mid = _register_linear(spectra, np.asarray(centers), sb, target - 0.5 * delta, px_reg, _REG_N)
                if mid is not None:
                    cg = _register_linear([sb], np.array([mid]), sg, mid + 0.5 * delta, px_reg, _REG_N)
                    raws.append(rb)
                    centers.append(mid)
                    spectra.append(sb)
            if cg is not None:
                raws.append(rg)
                centers.append(cg)
                spectra.append(sg)

        rod_query = params["aspect"][0] >= 2.0
        tiles = [_particles(raw, px, rod_query=rod_query) for raw in raws]
        found = _select(tiles, centers, rotation, origin, px, params["size_nm"], params["aspect"])
        return {"positions_nm": found}
    finally:
        try:
            stage.absolute_move(StagePosition(x=start.x, y=start.y))
        finally:
            try:
                optics.magnification.value = orig_mag
            finally:
                try:
                    optics.intensity = orig_intensity
                finally:
                    focus.defocus = orig_defocus
