"""Find particles in a 6 um square using a registered 4-tile 14kx TEM mosaic."""

import math

import numpy as np
from scipy import fft, ndimage as ndi
from scipy.spatial import cKDTree

from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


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
_REG_N = 512  # 512 -> 1024 zero-padded FFT: wrap-free & <0.5 nm precision


def _pad_spectrum(contrast):
    """Bandpass + 2x zero-padded rfft2 for wrap-free linear phase correlation."""
    band = ndi.gaussian_filter(contrast, 0.8) - ndi.gaussian_filter(contrast, 3.0)
    band -= band.mean()
    n = band.shape[0]
    return fft.rfft2(band, s=(2 * n, 2 * n))


def _linear_shift(spec_a, spec_b, n=_REG_N, max_frac=0.92):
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
    return shift, float(height / max(std, 1e-12))


def _register_linear(spectra, centers, spec, predicted, pixel, n=_REG_N):
    travel = (predicted - centers) / pixel
    overlap = np.prod(np.maximum(0.0, 1.0 - np.abs(travel) / n), axis=1)
    estimates = []
    for i in np.argsort(-overlap):
        if overlap[i] <= 0.05 and estimates:
            break
        delta, quality = _linear_shift(spectra[i], spec, n)
        if quality > 6.5:
            estimates.append((centers[i] + delta * pixel, quality))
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


def _fast_close_and_fill(mask):
    """4-connected binary closing followed by fast label-based hole filling."""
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
    is_out = np.zeros(n_bg + 1, dtype=bool)
    is_out[bg_lbl[0, :]] = True
    is_out[bg_lbl[-1, :]] = True
    is_out[bg_lbl[:, 0]] = True
    is_out[bg_lbl[:, -1]] = True
    is_out[0] = False
    return ~is_out[bg_lbl]


def _particles(raw, pixel):
    """Vectorized dark Fresnel edge segmentation and sub-pixel shape measurement."""
    med = float(np.median(raw[::4, ::4]))
    contrast = 1.0 - raw / med
    fine = _fast_gauss_05(contrast)
    lo, hi = np.percentile(fine[::4, ::4], [16, 84])
    noise = (hi - lo) / 2.0
    if noise <= 0.0:
        return np.empty((0, 4), dtype=np.float64)
    mask = _fast_close_and_fill(fine > 4.5 * noise)
    labels, n_lbl = ndi.label(mask, structure=np.ones((3, 3)))
    if n_lbl == 0:
        return np.empty((0, 4), dtype=np.float64)

    n = raw.shape[0]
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

    keep = (
        (cnt >= 3)
        & (xmin >= 3) & (ymin >= 3)
        & (xmax < n - 3) & (ymax < n - 3)
        & (fmax >= 8.0 * noise)
        & (cnt >= 0.60 * w * l)
    )
    keep[0] = False
    ids = np.nonzero(keep)[0]
    if len(ids) == 0:
        return np.empty((0, 4), dtype=np.float64)

    ratio = l[ids] / w[ids]
    diam = np.maximum(0.5, np.sqrt(4.0 * cnt[ids] / math.pi) - 0.6)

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
            r512 = 0.25 * (raw[0::2, 0::2] + raw[0::2, 1::2] + raw[1::2, 0::2] + raw[1::2, 1::2])
            med512 = float(np.median(r512[::4, ::4]))
            spec = _pad_spectrum(1.0 - r512 / med512)
            return raw, spec, px

        anc_span = px_anc * anc_raw.shape[0]
        span_est = anc_span * (orig_mag.nominal / survey_mag.nominal)
        s_cmd = min(1760.0, 0.40 * span_est)
        step_cmd = 2.0 * s_cmd

        # Tile 1 at (-s, -s)
        move((-s_cmd, -s_cmd))
        r1, s1, px = acq_tile()
        low, level = np.percentile(r1[::4, ::4], [1, 50])
        if not (level > 0 and low > 0.5 * level):
            for chg in (0.20, 0.30, 0.12, -0.20):
                optics.intensity = float(np.clip(orig_intensity + chg, 0.005, 0.995))
                r1, s1, px = acq_tile()
                low, level = np.percentile(r1[::4, ::4], [1, 50])
                if level > 0 and low > 0.5 * level:
                    break
        if level > 0.7 * _FULL_WELL:
            dose = float(np.clip(dose * 0.4 * _FULL_WELL / level, 0.005, 2.0))

        span = px * r1.shape[0]
        px_reg = 2.0 * px
        s_anc = _pad_spectrum(_resample_anchor(anc_raw, px_anc, px_reg, _REG_N))

        sh_a1, q_a1 = _linear_shift(s_anc, s1, _REG_N)
        if q_a1 < 6.0:
            raise ValueError("Could not register tile 1 to anchor")
        c1 = sh_a1 * px_reg

        # Tile 2 at (+s, -s): pure +X stage move -> calibrates +X axis & gain_x.
        move((step_cmd, 0.0))
        r2, s2, _ = acq_tile()
        sh_12, q_12 = _linear_shift(s1, s2, _REG_N)
        sh_a2, q_a2 = _linear_shift(s_anc, s2, _REG_N)
        if q_12 < 6.0 and q_a2 < 6.0:
            raise ValueError("Could not register tile 2")
        c2 = c1 + sh_12 * px_reg if q_12 >= 6.0 else sh_a2 * px_reg
        if q_12 >= 6.0 and q_a2 >= 6.0 and np.linalg.norm(sh_a2 * px_reg - c2) < 8.0 * px:
            c2 = (q_12 * c2 + q_a2 * sh_a2 * px_reg) / (q_12 + q_a2)

        # Tile 3 at (+s, +s): pure +Y stage move -> calibrates +Y axis & gain_y.
        move((0.0, step_cmd))
        r3, s3, _ = acq_tile()
        sh_23, q_23 = _linear_shift(s2, s3, _REG_N)
        sh_a3, q_a3 = _linear_shift(s_anc, s3, _REG_N)
        if q_23 < 6.0 and q_a3 < 6.0:
            raise ValueError("Could not register tile 3")
        c3 = c2 + sh_23 * px_reg if q_23 >= 6.0 else sh_a3 * px_reg
        if q_23 >= 6.0 and q_a3 >= 6.0 and np.linalg.norm(sh_a3 * px_reg - c3) < 8.0 * px:
            c3 = (q_23 * c3 + q_a3 * sh_a3 * px_reg) / (q_23 + q_a3)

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

        # Tile 4 at (-s, +s): compensate X reversal backlash so 4 tiles cover 100% of ROI.
        c3_stage = c3 @ rotation.T
        t4_stage = np.array([-1600.0, 1600.0], dtype=np.float64)
        d4 = t4_stage - c3_stage
        cmd4 = np.array([1.25 * d4[0] / max(gain_x, 0.4), d4[1] / max(gain_y, 0.4)], dtype=np.float64)
        move(cmd4)
        r4, s4, _ = acq_tile()
        ests = []
        for ref_s, ref_c in ((s3, c3), (s1, c1), (s_anc, np.zeros(2))):
            sh, q = _linear_shift(ref_s, s4, _REG_N)
            if q > 6.0:
                ests.append((ref_c + sh * px_reg, q))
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
            cmd = (delta @ rotation.T) / max(gain_med, 0.4)
            move(cmd)
            rg, sg, _ = acq_tile()
            cg = _register_linear(spectra, np.asarray(centers), sg, target, px_reg, _REG_N)
            if cg is None:
                move(-0.5 * cmd)
                rb, sb, _ = acq_tile()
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

        tiles = [_particles(raw, px) for raw in raws]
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
