"""Center C2 aperture via minimal-frame TEM two-CL reference and STEM pupil calibration.

Separates beam tilt from projector shift using two TEM diffraction camera
lengths (reusing the current camera length when in range), measures detector
parity and response live via fast image-shift probes followed by a beam-tilt
probe, and centers the physical C2 aperture directly from its spread-probe STEM
diffraction pupil. All temporary optical settings are cleanly restored in
ExitStack / finally blocks.
"""

import math
from collections import Counter, namedtuple
from contextlib import ExitStack

import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from autoscript_tem_microscope_client.enumerations import (
    CameraType,
    OpticalMode,
    ProjectorMode,
)
from autoscript_tem_microscope_client.structures import Point


SKILL = {
    "name": "center_c2_aperture",
    "task": "center_c2_aperture",
    "instrument": "TEM",
    "description": (
        "Establish the direct-beam axis at two TEM camera lengths and center "
        "the C2 pupil using calibrated physical aperture moves in STEM diffraction."
    ),
    "parameters": {},
}

_Disc = namedtuple("_Disc", "center radius ratio flux")
_NORM = np.linalg.norm


class _Reject(Exception):
    pass


class _Limit(Exception):
    pass


def _xy(p):
    return np.array([p.x, p.y], dtype=float)


def _point(v):
    return Point(float(v[0]), float(v[1]))


def _conformal_matrix(col0, parity):
    """Build orthogonal similarity 2x2 matrix from column 0 and measured parity."""
    a, b = float(col0[0]), float(col0[1])
    if parity >= 0.0:
        return np.array([[a, -b], [b, a]], dtype=float)
    return np.array([[a, b], [b, -a]], dtype=float)


def _fit_ellipse(points):
    """Fit a normalized ellipse with robust contour trimming."""
    origin = points.mean(axis=0)
    scale = float(np.median(_NORM(points - origin, axis=1)))
    if scale < 5.0:
        raise _Reject("small")

    x, y = ((points - origin) / scale).T
    design = np.column_stack((x * x, 2.0 * x * y, y * y, 2.0 * x, 2.0 * y))
    keep = np.ones(len(x), dtype=bool)
    scatter = 0.0

    for _ in range(3):
        n_keep = int(np.count_nonzero(keep))
        if n_keep < 0.80 * len(x):
            raise _Reject("broken_edge")

        q, _, rank, _ = np.linalg.lstsq(design[keep], np.ones(n_keep), rcond=None)
        matrix = np.array([[q[0], q[1]], [q[1], q[2]]])
        eigvals = np.linalg.eigvalsh(matrix)

        if rank < 5 or eigvals[0] <= 0 or eigvals[1] > 2.25 * eigvals[0]:
            raise _Reject("elongated")

        offset = -np.linalg.solve(matrix, q[3:])
        k = float(1.0 + offset @ matrix @ offset)
        axes = scale * np.sqrt(k / eigvals)
        radius = math.sqrt(float(axes.prod()))

        error = np.abs(design @ q - 1.0) * radius / (2.0 * k)
        scatter = float(np.median(error[keep]))
        updated = error <= max(0.8, 4.0 * scatter)
        if np.array_equal(keep, updated):
            break
        keep = updated

    if scatter > max(0.8, 0.025 * radius):
        raise _Reject("poor_fit")

    return origin + scale * offset, radius, float(axes[0] / axes[1])


def _measure(raw, exposure, allow_compact=False):
    """Fast subpixel disc measurement on tightly cropped ROI."""
    arr = np.asarray(raw)
    sat_limit = 65535.0 if arr.dtype == np.uint16 else 230000.0
    z = arr.astype(np.float32, copy=False)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise _Reject("invalid_frame")
    if float(z.max()) >= sat_limit:
        raise _Reject("saturated")

    h, w = z.shape
    border = np.concatenate((z[:4].ravel(), z[-4:].ravel(), z[:, :4].ravel(), z[:, -4:].ravel()))
    bg = float(np.median(border))
    noise = float(np.median(np.abs(border - bg)))

    if allow_compact:
        py, px = np.unravel_index(int(np.argmax(z)), (h, w))
        peak_val = float(z[py, px]) - bg
        if peak_val < max(40.0, 10.0 * noise):
            raise _Reject("dark")
        if px < 10 or py < 10 or px >= w - 10 or py >= h - 10:
            raise _Reject("clipped")
        b_max = float(border.max()) - bg
        if b_max > 0.24 * peak_val:
            raise _Reject("clipped")

        rad_win = 28
        y0, y1 = max(0, py - rad_win), min(h, py + rad_win + 1)
        x0, x1 = max(0, px - rad_win), min(w, px + rad_win + 1)
        roi = np.maximum(z[y0:y1, x0:x1].astype(np.float64) - bg, 0.0)
        smooth = ndimage.gaussian_filter(roi, 0.8)
        smax = float(smooth.max())
        if smax < max(30.0, 8.0 * noise):
            raise _Reject("dark")

        labels, _ = ndimage.label(smooth > 0.15 * smax)
        comp = int(labels[py - y0, px - x0])
        if comp == 0:
            raise _Reject("missing_core")
        mask = labels == comp
        area_half = float(np.count_nonzero((smooth > 0.50 * smax) & mask))
        r_eq = math.sqrt(area_half / math.pi)
        if r_eq < 2.2:
            raise _Reject("small")

        if r_eq < 6.8:
            if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                raise _Reject("clipped")
            weights = np.where(mask, roi, 0.0)
            total = float(weights.sum())
            if total <= 0.0 or not math.isfinite(total):
                raise _Reject("invalid_flux")
            cy, cx = ndimage.center_of_mass(weights)
            center_full = np.array([cx + x0, cy + y0], dtype=float)
            det_center = (np.array([w, h], dtype=float) - 1.0) / 2.0
            return _Disc(center_full - det_center, r_eq, 1.0, total / float(exposure))

    coarse = z.reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    c_amp = float(coarse.max() - bg)
    if c_amp < max(15.0, 6.0 * noise):
        raise _Reject("dark")

    b_max = float(max(coarse[0].max(), coarse[-1].max(), coarse[:, 0].max(), coarse[:, -1].max()))
    if (b_max - bg) > 0.24 * c_amp:
        raise _Reject("clipped")

    mask = coarse > (bg + 0.15 * c_amp)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise _Reject("dark")

    pad = 12
    y0 = max(0, int(ys.min()) * 4 - pad)
    y1 = min(h, (int(ys.max()) + 1) * 4 + pad)
    x0 = max(0, int(xs.min()) * 4 - pad)
    x1 = min(w, (int(xs.max()) + 1) * 4 + pad)

    roi = z[y0:y1, x0:x1].astype(np.float64)
    smooth = ndimage.gaussian_filter(roi, 1.25)
    amp = float(smooth.max() - bg)
    if amp < max(20.0, 8.0 * noise):
        raise _Reject("dark")

    norm = (smooth - bg) / amp
    fits = []
    for level in (0.35, 0.50, 0.65):
        edge = max(find_contours(norm, level), key=len, default=None)
        if edge is not None and len(edge) >= 30 and _NORM(edge[0] - edge[-1]) < 1.5:
            fits.append(_fit_ellipse(edge[:, ::-1]))

    if len(fits) < 2:
        raise _Reject("missing_edge")

    centers = np.asarray([f[0] for f in fits])
    radii = np.asarray([f[1] for f in fits])
    ratios = np.asarray([f[2] for f in fits])

    center_roi = centers.mean(axis=0)
    radius = float(np.median(radii))
    if float(np.max(_NORM(centers - center_roi, axis=1))) > 0.45:
        raise _Reject("inconsistent_edges")

    center_full = center_roi + np.array([x0, y0], dtype=float)
    cx, cy = int(round(center_roi[0])), int(round(center_roi[1]))
    rh, rw = norm.shape
    half = max(2, int(0.25 * radius))
    if cx - half < 0 or cy - half < 0 or cx + half >= rw or cy + half >= rh:
        raise _Reject("clipped_core")

    core = norm[cy - half:cy + half + 1, cx - half:cx + half + 1]
    if float(np.percentile(core, 10)) < 0.35:
        raise _Reject("unlit_core")

    det_center = (np.array([w, h], dtype=float) - 1.0) / 2.0
    flux = float(np.maximum(roi - bg, 0.0).sum()) / float(exposure)
    return _Disc(center_full - det_center, radius, float(np.median(ratios)), flux)


def _solve(matrix, residual):
    if not np.isfinite(matrix).all() or not np.isfinite(residual).all() or np.linalg.cond(matrix) > 30.0:
        raise _Reject("singular_response")
    return np.linalg.solve(matrix, -residual)


def run(microscope, **params) -> dict:
    optics = microscope.optics
    deflectors = optics.deflectors
    aperture = optics.aperture_mechanisms.C2
    camera_length = optics.camera_length

    start = _xy(aperture.position)
    best = start.copy()
    cur_c2 = start.copy()

    frames = 0
    frame_limit = 24
    rejected = Counter()
    exposures = {}
    diagnostics = {}
    reliable = False

    cur_cl_nominal = None
    cl_cache = {}

    def get_avail_cl(mode_key):
        if mode_key not in cl_cache:
            vals = [v for v in camera_length.available_values if float(v.nominal) > 0.0]
            if not vals:
                raise _Reject("no_camera_lengths")
            cl_cache[mode_key] = vals
        return cl_cache[mode_key]

    def nearest(target, mode_key):
        vals = get_avail_cl(mode_key)
        return min(vals, key=lambda v: abs(math.log(float(v.nominal) / target)))

    def set_cl(length):
        nonlocal cur_cl_nominal
        nom = float(length.nominal)
        if cur_cl_nominal is None or abs(cur_cl_nominal - nom) > 1e-9:
            camera_length.value = length
            cur_cl_nominal = nom

    def move_c2(target):
        nonlocal cur_c2
        aperture.position = _point(target)
        cur_c2 = np.asarray(target, dtype=float).copy()
        return cur_c2

    def shot(length=None, pupil=False, default_exp=None, allow_compact=False):
        nonlocal frames
        if length is not None:
            set_cl(length)
            nom = float(length.nominal)
        else:
            nom = cur_cl_nominal if cur_cl_nominal is not None else -1.0

        key = (pupil, nom)
        if default_exp is None:
            default_exp = 0.25 if pupil else 0.006
        exposure = exposures.get(key, default_exp)

        for _ in range(3):
            if frames >= frame_limit:
                raise _Limit()
            frames += 1
            image = microscope.acquisition.acquire_camera_image(
                CameraType.BM_CETA, 512, float(exposure)
            )
            try:
                disc = _measure(image.data, exposure, allow_compact=allow_compact)
            except _Reject as exc:
                reason = str(exc)
                rejected[reason] += 1
                if reason == "saturated" and exposure > 0.001:
                    peak = max(float(np.max(image.data)), 1.0)
                    exposure = max(0.001, exposure * min(0.45, 30000.0 / peak))
                    continue
                if reason == "dark" and exposure < 0.8:
                    exposure = min(0.8, exposure * 4.0)
                    continue
                raise
            exposures[key] = exposure
            return disc
        raise _Reject("exposure_calibration_failed")

    def align_reference(initial_tilt, initial_is, orig_tem_cl):
        short = None
        lo = None
        orig_nom = float(orig_tem_cl.nominal)
        if 0.18 <= orig_nom <= 0.65:
            exp_short = min(0.004, max(0.001, 0.001 * (orig_nom / 0.235) ** 2))
            try:
                lo = shot(None, default_exp=exp_short, allow_compact=True)
                short = orig_tem_cl
            except _Reject:
                pass

        if short is None:
            for near in (0.46, 0.38, 0.295, 0.59):
                cand = nearest(near, "tem")
                exp_short = min(0.004, max(0.001, 0.001 * (float(cand.nominal) / 0.235) ** 2))
                try:
                    lo = shot(cand, default_exp=exp_short, allow_compact=True)
                    short = cand
                    break
                except _Reject:
                    continue
        if short is None:
            raise _Reject("no_direct_short")

        off_lo = float(_NORM(lo.center))
        if off_lo < 70.0:
            far_candidates = (1.15, 0.93, 0.73, 0.59)
        else:
            far_candidates = (0.93, 0.73, 0.59)

        long = None
        hi = None
        for far in far_candidates:
            cand = nearest(far, "tem")
            cl_ratio = float(cand.nominal) / float(short.nominal)
            if cl_ratio < 1.8:
                continue
            exp_long = min(0.030, max(0.005, 0.0012 * (float(cand.nominal) / 0.235) ** 2))
            try:
                hi = shot(cand, default_exp=exp_long)
                r_scale = lo.radius * float(cand.nominal) / (hi.radius * float(short.nominal))
                if abs(r_scale - 1.0) < 0.22:
                    long = cand
                    break
                rejected["reference_scale_mismatch"] += 1
            except _Reject:
                continue
        if long is None:
            raise _Reject("no_direct_pair")

        diagnostics["reference_camera_lengths_m"] = [float(short.nominal), float(long.nominal)]
        baseline = np.concatenate((lo.center, hi.center))
        diagnostics["initial_reference_px"] = baseline.tolist()

        cur_bt = initial_tilt.copy()
        cur_is = initial_is.copy()
        cur_c = hi.center.copy()

        # Probe image_shift X & Y first to measure exact 2x2 M_is, isotropy, and detector parity.
        is_steps = []
        is_resps = []
        for ax in (0, 1):
            step_mag = 0.60 if abs(cur_c[ax]) < 125.0 else 0.32
            s0 = -1.0 if cur_c[ax] > 60.0 else 1.0
            for factor in (s0, -s0, 0.5 * s0, -0.5 * s0):
                delta_um = np.zeros(2)
                delta_um[ax] = factor * step_mag
                cand_is = cur_is + delta_um * 1e-6
                try:
                    deflectors.image_shift = _point(cand_is)
                    nxt = shot(long)
                    resp = nxt.center - cur_c
                    if _NORM(resp) > 2.0:
                        cur_is = cand_is
                        cur_c = nxt.center
                        is_steps.append(delta_um)
                        is_resps.append(resp)
                        break
                    rejected["weak_reference_response"] += 1
                except _Reject:
                    continue
            else:
                raise _Reject("weak_reference_probe")

        m_is = np.column_stack(is_resps) @ np.linalg.inv(np.column_stack(is_steps))
        parity = 1.0 if np.linalg.det(m_is) >= 0.0 else -1.0
        isotropic = float(np.linalg.cond(m_is)) < 1.15

        # Probe beam_tilt last: 1 axis when detector is isotropic (using measured parity), else 2 axes.
        bt_axes = (0,) if isotropic else (0, 1)
        bt_steps = []
        bt_resps = []
        for ax in bt_axes:
            step_mag = 1.8 if abs(cur_c[ax]) < 125.0 else 1.0
            s0 = -1.0 if cur_c[ax] > 60.0 else 1.0
            for factor in (s0, -s0, 0.5 * s0, -0.5 * s0):
                delta_mrad = np.zeros(2)
                delta_mrad[ax] = factor * step_mag
                cand_bt = cur_bt + delta_mrad * 1e-3
                try:
                    deflectors.beam_tilt = _point(cand_bt)
                    nxt = shot(long)
                    resp = nxt.center - cur_c
                    if _NORM(resp) > 2.0:
                        cur_bt = cand_bt
                        cur_c = nxt.center
                        bt_steps.append(delta_mrad)
                        bt_resps.append(resp)
                        break
                    rejected["weak_reference_response"] += 1
                except _Reject:
                    continue
            else:
                raise _Reject("weak_reference_probe")

        if len(bt_steps) == 1:
            col0 = bt_resps[0] / bt_steps[0][0]
            m_bt = _conformal_matrix(col0, parity)
        else:
            m_bt = np.column_stack(bt_resps) @ np.linalg.inv(np.column_stack(bt_steps))

        ratio_cl = float(short.nominal) / float(long.nominal)
        jacobian = np.vstack((
            np.hstack((m_bt * ratio_cl, m_is)),
            np.hstack((m_bt, m_is)),
        ))
        diagnostics["reference_condition"] = float(np.linalg.cond(jacobian))
        diagnostics["measured_parity"] = float(parity)

        u = _solve(jacobian, baseline)
        if _NORM(u[:2]) > 12.0 or _NORM(u[2:]) > 4.0:
            raise _Reject("excess_reference_step")

        deflectors.beam_tilt = _point(initial_tilt + u[:2] * 1e-3)
        deflectors.image_shift = _point(initial_is + u[2:] * 1e-6)
        return parity, isotropic

    def center_pupil(parity, isotropic, stem_restore):
        nonlocal best, cur_cl_nominal
        cur_cl_nominal = None

        baseline = None
        try:
            cand = shot(None, pupil=True, default_exp=0.25)
            if 30.0 <= cand.radius <= 175.0 and cand.ratio < 1.15:
                baseline = cand
        except _Reject:
            pass

        if baseline is None:
            orig_stem_cl = camera_length.value
            stem_restore.callback(setattr, camera_length, "value", orig_stem_cl)
            for target in (0.098, 0.125, 0.077, 0.060):
                length = nearest(target, "stem")
                try:
                    cand = shot(length, pupil=True, default_exp=0.25)
                    if 30.0 <= cand.radius <= 175.0 and cand.ratio < 1.15:
                        baseline = cand
                        break
                    rejected["unsuitable_pupil_geometry"] += 1
                except _Reject:
                    continue
            if baseline is None:
                raise _Reject("no_pupil")

        diagnostics["initial_pupil_px"] = baseline.center.tolist()
        diagnostics["pupil_radius_px"] = float(baseline.radius)

        def read():
            disc = shot(None, pupil=True)
            if (
                abs(disc.radius / baseline.radius - 1.0) > 0.03
                or disc.ratio > 1.15
                or abs(disc.flux / baseline.flux - 1.0) > 0.15
            ):
                raise _Reject("pupil_changed")
            return disc

        c2_axes = (0,) if isotropic else (0, 1)
        shifts = []
        motions = []
        cur_p = baseline.center.copy()
        for ax in c2_axes:
            direction = np.zeros(2)
            direction[ax] = 1.0
            s0 = -1.0 if cur_p[ax] > 20.0 else 1.0
            for step_um in (s0 * 14.0, -s0 * 14.0, s0 * 8.0, -s0 * 5.0):
                target = cur_c2 + step_um * 1e-6 * direction
                try:
                    prev_c2 = cur_c2.copy()
                    move_c2(target)
                    nxt = read()
                    change = nxt.center - cur_p
                    if _NORM(change) > 2.0:
                        shifts.append(change)
                        motions.append((cur_c2 - prev_c2) * 1e6)
                        cur_p = nxt.center
                        break
                    rejected["weak_aperture_response"] += 1
                except _Reject:
                    continue
            else:
                raise _Reject("weak_aperture_probe")

        if len(shifts) == 1:
            col0 = shifts[0] / motions[0][0]
            jacobian = _conformal_matrix(col0, parity)
        else:
            movement = np.column_stack(motions)
            if np.linalg.cond(movement) > 15.0:
                raise _Reject("degenerate_aperture_probes")
            jacobian = np.column_stack(shifts) @ np.linalg.inv(movement)

        diagnostics["aperture_px_per_um"] = jacobian.tolist()
        diagnostics["aperture_response_condition"] = float(np.linalg.cond(jacobian))

        correction_um = _solve(jacobian, cur_p)
        dist_um = float(_NORM(correction_um))
        if dist_um > 45.0:
            correction_um *= 45.0 / dist_um

        best = cur_c2 + correction_um * 1e-6

    try:
        with ExitStack() as restore:
            orig_intensity = optics.intensity
            orig_spot = optics.spot_size_index
            orig_is = _xy(deflectors.image_shift)
            orig_bt = _xy(deflectors.beam_tilt)
            orig_proj = optics.projector_mode
            orig_opt = optics.optical_mode

            restore.callback(setattr, optics, "intensity", orig_intensity)
            restore.callback(setattr, optics, "spot_size_index", orig_spot)
            restore.callback(setattr, deflectors, "image_shift", _point(orig_is))
            restore.callback(setattr, deflectors, "beam_tilt", _point(orig_bt))
            restore.callback(setattr, optics, "projector_mode", orig_proj)

            optics.intensity = 0.56
            optics.spot_size_index = 8
            if orig_proj != ProjectorMode.DIFFRACTION:
                optics.projector_mode = ProjectorMode.DIFFRACTION

            orig_tem_cl = camera_length.value
            cur_cl_nominal = float(orig_tem_cl.nominal)
            restore.callback(setattr, camera_length, "value", orig_tem_cl)

            parity, isotropic = align_reference(orig_bt, orig_is, orig_tem_cl)

            with ExitStack() as stem_restore:
                stem_restore.callback(setattr, optics, "projector_mode", ProjectorMode.DIFFRACTION)
                stem_restore.callback(setattr, optics, "optical_mode", orig_opt)

                optics.optical_mode = OpticalMode.STEM
                optics.intensity = 0.86
                center_pupil(parity, isotropic, stem_restore)

            move_c2(best)
            reliable = True

    except _Limit:
        rejected["frame_budget"] += 1
    except (_Reject, np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
        rejected[str(exc) or type(exc).__name__] += 1
    finally:
        if _NORM(cur_c2 - best) > 1e-12:
            move_c2(best)

    diagnostics.update(
        frames=int(frames),
        rejections=dict(rejected),
        net_aperture_motion_m=float(_NORM(best - start)),
    )
    return {
        "c2_position_m": best.tolist(),
        "reliable": bool(reliable),
        "diagnostics": diagnostics,
    }
