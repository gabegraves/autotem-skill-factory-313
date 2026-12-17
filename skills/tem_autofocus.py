import math
import numpy as np
from scipy.fft import fft, fftfreq, rfft2
from scipy.ndimage import gaussian_filter1d

from autoscript_tem_microscope_client.enumerations import CameraType, FixedReadoutArea
from autoscript_tem_microscope_client.structures import (
    CameraAcquisitionSettings,
    StagePosition,
)


SKILL = {
    "name": "tem_autofocus",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": (
        "Bring the objective to Gaussian focus rapidly via physics-calibrated "
        "CTF Thon-ring frequency fitting on half-readout BM-Ceta frames."
    ),
    "parameters": {},
}


def _relativistic_lambda_nm(voltage_v):
    v = float(voltage_v)
    if not math.isfinite(v) or v <= 0.0:
        v = 200_000.0
    return 1.2264262 / math.sqrt(v * (1.0 + 0.97847573e-6 * v))


def _make_ctf_analyzer(shape, pixel_nm, nbins=256):
    h, w = shape
    window = np.outer(np.hanning(h), np.hanning(w))

    fy = np.fft.fftfreq(h, d=pixel_nm)[:, None]
    fx = np.fft.rfftfreq(w, d=pixel_nm)[None, :]
    q2_2d = fx * fx + fy * fy
    phi_2d = np.mod(np.arctan2(fy, fx), math.pi)

    q2_max = (0.47 / pixel_nm) ** 2
    dq2 = q2_max / nbins
    idx_2d = np.minimum((q2_2d / dq2).astype(np.int32), nbins)
    idx_flat = idx_2d.ravel()

    cnt = np.bincount(idx_flat, minlength=nbins + 1)[:nbins]
    valid = cnt > 0
    grid = np.arange(nbins)
    q2_axis = (grid + 0.5) * dq2

    # Precompute 4 azimuthal sectors (45 deg each) for astigmatism fallback
    sector_ids = np.minimum((phi_2d / (math.pi / 4.0)).astype(np.int32), 3).ravel()
    sector_masks = [sector_ids == s for s in range(4)]

    # Sharpness band edges (normalized Nyquist fraction) for non-amorphous fallback
    r2_norm = q2_2d * (pixel_nm * pixel_nm)
    edges = np.array([0.012, 0.032, 0.065, 0.115, 0.185, 0.275, 0.375, 0.465])
    bands = np.searchsorted(edges * edges, r2_norm).ravel()
    band_cnt = np.maximum(np.bincount(bands, minlength=len(edges) + 1), 1)
    band_w = np.array([0.4, 0.7, 1.0, 1.2, 1.4, 1.3, 1.1])

    def _fit_spectrum(spec, lam_nm, cs_nm, df_max=8500.0):
        best = None
        # Longer windows resolve small defocus; shorter low-q windows resolve huge defocus
        band_specs = (
            (nbins, 220.0, df_max),
            (128, 900.0, df_max),
            (64, 5000.0, df_max),
        )
        nfft = 8192
        freqs = -fftfreq(nfft, d=dq2)
        dfs = freqs / lam_nm

        for stop, d_lo, d_hi in band_specs:
            if stop > nbins:
                continue
            start = 4
            q2 = q2_axis[start:stop]
            y = spec[start:stop]
            bg_sigma = max(14.0, (stop - start) / 6.0)
            s = y - gaussian_filter1d(y, sigma=bg_sigma, mode="reflect")
            t_lin = np.linspace(-1.0, 1.0, len(s))
            s = s - np.polyval(np.polyfit(t_lin, s, 2), t_lin)

            w_q = np.hanning(len(s))
            s_w = s * w_q
            s_norm = float(np.linalg.norm(s_w)) + 1e-12
            w_sum = float(w_q.sum()) + 1e-12
            cos_norm = math.sqrt(0.5 * float(np.sum(w_q * w_q))) + 1e-12

            phi_cs = math.pi * cs_nm * (lam_nm ** 3) * (q2 ** 2)
            z = s_w * np.exp(1j * phi_cs)
            Z = fft(z, n=nfft)
            phase0 = np.exp(2j * math.pi * freqs * q2[0])
            approx = -np.real(Z * phase0) / (s_norm * cos_norm)

            def _refine(sign_pos):
                if sign_pos:
                    mask = (dfs >= d_lo) & (dfs <= d_hi)
                else:
                    mask = (dfs <= -d_lo) & (dfs >= -d_hi)
                idxs = np.nonzero(mask)[0]
                if idxs.size == 0:
                    return (d_lo if sign_pos else -d_lo), 0.0
                k_best = idxs[int(np.argmax(approx[idxs]))]
                df0 = float(dfs[k_best])
                loc = np.linspace(df0 - 55.0, df0 + 55.0, 111)
                arg = 2.0 * math.pi * lam_nm * loc[:, None] * q2[None, :] + phi_cs[None, :]
                basis = -np.cos(arg) * w_q[None, :]
                basis = basis - (basis.sum(axis=1, keepdims=True) / w_sum) * w_q[None, :]
                b_norm = np.linalg.norm(basis, axis=1) + 1e-12
                c_loc = (basis @ s_w) / (b_norm * s_norm)
                j = int(np.argmax(c_loc))
                df_ref = float(loc[j])
                c_ref = float(c_loc[j])
                if 0 < j < len(loc) - 1:
                    l_v, m_v, r_v = c_loc[j - 1], c_loc[j], c_loc[j + 1]
                    curv = l_v - 2.0 * m_v + r_v
                    if curv < -1e-12:
                        frac = float(np.clip(0.5 * (l_v - r_v) / curv, -0.5, 0.5))
                        df_ref = float(loc[j] + frac * (loc[1] - loc[0]))
                return df_ref, c_ref

            dp, cp = _refine(True)
            dn, cn = _refine(False)
            peak = max(cp, cn)
            if best is None or peak > best["c_max"]:
                best = {
                    "df_pos": dp,
                    "c_pos": cp,
                    "df_neg": dn,
                    "c_neg": cn,
                    "c_max": peak,
                }
        return best

    def analyze(arr, lam_nm, cs_nm):
        arr_f = arr.astype(np.float64, copy=False)
        mean = float(np.mean(arr_f))
        x = (arr_f - mean) / max(abs(mean), 1.0)
        F = rfft2(x * window)
        P_flat = (F.real * F.real + F.imag * F.imag).ravel()

        # Linear radial power spectrum (highest SNR on clean amorphous film)
        pwr = np.bincount(idx_flat, weights=P_flat, minlength=nbins + 1)[:nbins]
        spec_lin = np.log(np.interp(grid, grid[valid], pwr[valid] / cnt[valid]) + 1e-16)
        res = _fit_spectrum(spec_lin, lam_nm, cs_nm)

        # If weak (e.g. hole edge streak or crystal Bragg spots), try outlier-robust log-mean
        if res["c_max"] < 0.70:
            logP = np.log(P_flat + 1e-16)
            lpwr = np.bincount(idx_flat, weights=logP, minlength=nbins + 1)[:nbins]
            spec_geo = np.interp(grid, grid[valid], lpwr[valid] / cnt[valid])
            res_geo = _fit_spectrum(spec_geo, lam_nm, cs_nm)
            if res_geo["c_max"] > res["c_max"]:
                res = res_geo

        # If still weak (e.g. strong 2-fold objective astigmatism), try 4-sector average
        if res["c_max"] < 0.55:
            sec_pos, sec_neg, sec_c = [], [], []
            for sm in sector_masks:
                idx_s = idx_flat[sm]
                p_s = P_flat[sm]
                cnt_s = np.bincount(idx_s, minlength=nbins + 1)[:nbins]
                val_s = cnt_s > 0
                if int(np.sum(val_s)) < 64:
                    continue
                pwr_s = np.bincount(idx_s, weights=p_s, minlength=nbins + 1)[:nbins]
                sp_s = np.log(np.interp(grid, grid[val_s], pwr_s[val_s] / cnt_s[val_s]) + 1e-16)
                rs = _fit_spectrum(sp_s, lam_nm, cs_nm)
                if rs["c_max"] >= 0.45:
                    sec_pos.append(rs["df_pos"])
                    sec_neg.append(rs["df_neg"])
                    sec_c.append(rs["c_max"])
            if len(sec_c) >= 3 and float(np.mean(sec_c)) > res["c_max"]:
                cm = float(np.mean(sec_c))
                res = {
                    "df_pos": float(np.mean(sec_pos)),
                    "c_pos": cm,
                    "df_neg": float(np.mean(sec_neg)),
                    "c_neg": cm,
                    "c_max": cm,
                }

        band_p = np.bincount(bands, weights=P_flat, minlength=len(edges) + 1) / band_cnt
        sharpness = float(np.average(np.log(band_p[1:-1] + 1e-16), weights=band_w))
        res["sharpness"] = sharpness
        return res

    return analyze


def _resolve_pair(u1, r1, u2, r2):
    """Test both sign hypotheses between two defocus measurements u1 and u2."""
    delta = u2 - u1
    # Hypothesis +: true defocus at u1 is +r1["df_pos"]
    d2_pred_p = r1["df_pos"] + delta
    if d2_pred_p >= 0.0:
        d2_meas_p, c2_p = r2["df_pos"], r2["c_pos"]
    else:
        d2_meas_p, c2_p = r2["df_neg"], r2["c_neg"]
    err_p = abs(d2_meas_p - d2_pred_p)

    # Hypothesis -: true defocus at u1 is r1["df_neg"] (< 0)
    d2_pred_n = r1["df_neg"] + delta
    if d2_pred_n >= 0.0:
        d2_meas_n, c2_n = r2["df_pos"], r2["c_pos"]
    else:
        d2_meas_n, c2_n = r2["df_neg"], r2["c_neg"]
    err_n = abs(d2_meas_n - d2_pred_n)

    if err_p <= err_n:
        return d2_meas_p, c2_p, err_p, err_n
    return d2_meas_n, c2_n, err_n, err_p


def _choose_step(r):
    d_mag = 0.5 * (abs(r["df_pos"]) + abs(r["df_neg"]))
    if d_mag <= 950.0:
        return 1400.0
    if d_mag <= 2400.0:
        return 450.0
    return -450.0


def run(microscope, **params) -> dict:
    stage = microscope.specimen.stage
    st_pos = stage.position
    orig_a = float(st_pos.a) if st_pos.a is not None else None
    tilt_zeroed = False
    if orig_a is not None and abs(orig_a) > 1e-8:
        stage.absolute_move(StagePosition(a=0.0))
        tilt_zeroed = True

    orig_x = float(st_pos.x) if st_pos.x is not None else None
    orig_y = float(st_pos.y) if st_pos.y is not None else None
    stage_shifted = False

    focus = microscope.optics.focusing.tem
    acquisition = microscope.acquisition

    analyzers = {}
    exposure_s = 0.16
    use_advanced = True
    cur_u = None

    def set_focus(value_nm):
        nonlocal cur_u
        focus.defocus = float(value_nm * 1e-9)
        cur_u = float(value_nm)

    def acquire_and_analyze():
        nonlocal use_advanced, cur_u
        if use_advanced:
            try:
                settings = CameraAcquisitionSettings(
                    CameraType.BM_CETA,
                    512,
                    exposure_s,
                    fixed_readout_area=FixedReadoutArea.HALF,
                )
                image = acquisition.acquire_camera_image_advanced(settings)
            except Exception:
                use_advanced = False
                image = acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exposure_s)
        else:
            image = acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exposure_s)

        arr = np.asarray(image.data)
        px_nm = float(image.metadata.binary_result.pixel_size.x) * 1e9
        opt = getattr(image.metadata, "optics", None)
        ht_v = getattr(opt, "acceleration_voltage", None) if opt is not None else None
        cs_m = getattr(opt, "spherical_aberration", None) if opt is not None else None
        df_m = getattr(opt, "defocus", None) if opt is not None else None

        if cur_u is None:
            if df_m is not None:
                cur_u = float(df_m) * 1e9
            else:
                cur_u = float(focus.defocus) * 1e9

        lam_nm = _relativistic_lambda_nm(ht_v if ht_v else 200_000.0)
        cs_nm = float(cs_m) * 1e9 if cs_m is not None else 1.2e6

        key = (arr.shape, round(px_nm, 5))
        analyzer = analyzers.get(key)
        if analyzer is None:
            analyzer = _make_ctf_analyzer(arr.shape, px_nm)
            analyzers[key] = analyzer

        res = analyzer(arr, lam_nm, cs_nm)
        return cur_u, res

    def _pair_solve_from_anchor(u_a, r_a):
        delta = _choose_step(r_a)
        u_b = u_a + delta
        set_focus(u_b)
        dir_b = 1.0 if delta > 0.0 else -1.0
        u_b, r_b = acquire_and_analyze()
        if r_b["c_max"] >= 0.55:
            d_b, c_b, err_best, err_other = _resolve_pair(u_a, r_a, u_b, r_b)
            if err_best <= 45.0 and err_other >= 180.0 and c_b >= 0.55 and abs(d_b) >= 300.0:
                return (u_b - d_b), dir_b, u_b, r_b
        return None, dir_b, u_b, r_b

    target = None
    approach_dir = 1.0

    try:
        # Frame 1: acquire directly at initial focus (zero pre-move)
        u1, r1 = acquire_and_analyze()

        if r1["c_max"] >= 0.55:
            target, approach_dir, u2, r2 = _pair_solve_from_anchor(u1, r1)
            # If Frame 1 was near-zero bias or noisy, Frame 2 may still be a clean anchor
            if target is None and r2["c_max"] >= 0.55:
                target, approach_dir, _, _ = _pair_solve_from_anchor(u2, r2)
        else:
            # Weak Frame 1: could be near focus OR over a vacuum hole
            u2_cmd = u1 + 1400.0
            set_focus(u2_cmd)
            u2, r2 = acquire_and_analyze()
            if r2["c_max"] >= 0.55:
                target, approach_dir, _, _ = _pair_solve_from_anchor(u2, r2)

        # Hole rescue: if both focus positions lacked Thon rings, shift laterally to find film
        if target is None and orig_x is not None and orig_y is not None:
            offsets_um = (
                (1.6, 0.0),
                (0.0, 1.6),
                (-1.6, 0.0),
                (0.0, -1.6),
                (1.6, 1.6),
                (-1.6, -1.6),
                (2.5, 0.0),
                (0.0, 2.5),
            )
            for dx_um, dy_um in offsets_um:
                stage.absolute_move(
                    StagePosition(x=orig_x + dx_um * 1e-6, y=orig_y + dy_um * 1e-6)
                )
                stage_shifted = True
                u_h, r_h = acquire_and_analyze()
                if r_h["c_max"] >= 0.55:
                    target, approach_dir, u_h2, r_h2 = _pair_solve_from_anchor(u_h, r_h)
                    if target is None and r_h2["c_max"] >= 0.55:
                        target, approach_dir, _, _ = _pair_solve_from_anchor(u_h2, r_h2)
                    if target is not None:
                        break

        # Final fallback: compact sharpness search if specimen has no amorphous carbon at all
        if target is None:
            ref = u1
            grid = ref + np.linspace(-3000.0, 3000.0, 9)
            set_focus(grid[0] - 180.0)
            scores = []
            for pos in grid:
                set_focus(pos)
                _, r_s = acquire_and_analyze()
                scores.append(r_s["sharpness"])
            scores = np.asarray(scores, dtype=np.float64)
            best_i = int(np.argmax(scores))
            est = float(grid[best_i])
            fine = est + np.linspace(-600.0, 600.0, 7)
            set_focus(fine[0] - 180.0)
            f_scores = []
            for pos in fine:
                set_focus(pos)
                _, r_f = acquire_and_analyze()
                f_scores.append(r_f["sharpness"])
            f_scores = np.asarray(f_scores, dtype=np.float64)
            fi = int(np.argmax(f_scores))
            target = float(fine[fi])
            if 0 < fi < len(fine) - 1:
                l_v, m_v, r_v = f_scores[fi - 1], f_scores[fi], f_scores[fi + 1]
                curv = l_v - 2.0 * m_v + r_v
                if curv < -1e-12:
                    frac = float(np.clip(0.5 * (l_v - r_v) / curv, -0.5, 0.5))
                    target = float(fine[fi] + frac * (fine[1] - fine[0]))
            approach_dir = 1.0

        # Land on target matching the exact hysteresis approach direction of the anchor frame
        if (target - cur_u) * approach_dir > 15.0:
            set_focus(target)
        else:
            set_focus(target - approach_dir * 180.0)
            set_focus(target)
    finally:
        restore_kwargs = {}
        if stage_shifted and orig_x is not None and orig_y is not None:
            restore_kwargs["x"] = orig_x
            restore_kwargs["y"] = orig_y
        if tilt_zeroed and orig_a is not None:
            restore_kwargs["a"] = orig_a
        if restore_kwargs:
            stage.absolute_move(StagePosition(**restore_kwargs))

    return {"defocus_m": float(cur_u * 1e-9)}
