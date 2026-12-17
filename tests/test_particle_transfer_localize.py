"""Unit tests for general Fresnel transfer localization in skills/find_particles.py."""
from __future__ import annotations

import math

import numpy as np

from autotem.compliance import check_skill_file
from autotem.paths import REPO_ROOT as REPO
from skills import find_particles as fp


def test_stage0_compliance_find_particles():
    rep = check_skill_file(REPO / "skills/find_particles.py", expected_task="find_particles")
    assert rep.ok, f"Stage-0 compliance violations: {rep.violations}"


def test_bounded_hole_fill_keeps_particles_and_skips_support_holes():
    mask = np.zeros((256, 256), dtype=bool)
    # Small hollow square particle rim (16x16 -> interior 14x14 = 196 px <= 1800)
    mask[30:46, 30:46] = True
    mask[32:44, 32:44] = False
    # Large enclosed carbon support hole rim (70x70 -> interior 66x66 = 4356 px > 1800)
    mask[100:170, 100:170] = True
    mask[102:168, 102:168] = False

    out = fp._fast_close_and_fill(mask, max_hole_px=1800)
    assert out[38, 38], "Small hollow particle interior should be filled"
    assert not out[135, 135], "Large enclosed support hole interior must stay empty"


def test_support_web_skips_straight_thin_needle():
    rng = np.random.default_rng(7)
    fine = rng.normal(0.0, 0.004, size=(512, 512)).astype(np.float32)
    # Straight diagonal needle (~120 px long, ~5 px wide, well inside tile)
    for t in range(-60, 61):
        cx = round(256 + t * 0.707)
        cy = round(256 + t * 0.707)
        fine[cy - 2 : cy + 3, cx - 2 : cx + 3] = 0.20
    web = fp._detect_support_web(fine, 0.004)
    assert int(web.sum()) == 0, "Isolated straight needle must not be flagged as a support web"


def test_particles_recovered_on_lacey_strand_with_fresnel_edges():
    """Synthetic lacey carbon ribbon spanning the tile with dark/bright Fresnel fringes
    and three compact particles sitting directly on top of the strand."""
    rng = np.random.default_rng(42)
    n = 512
    px = 4.28
    base_counts = 140000.0
    contrast = rng.normal(0.0, 0.004, size=(n, n)).astype(np.float32)

    # Gently curved horizontal lacey strand spanning x = 0..511 (width ~26 px)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    y_center = 256.0 + 28.0 * np.sin(2.0 * math.pi * xx / 900.0)
    dy = np.abs(yy - y_center)
    # Carbon interior + dark inner Fresnel rim + bright outer Fresnel rim
    contrast += np.where(dy < 11.0, 0.02, 0.0)
    contrast += 0.16 * np.exp(-0.5 * ((dy - 11.5) / 1.1) ** 2)
    contrast -= 0.18 * np.exp(-0.5 * ((dy - 14.0) / 1.1) ** 2)

    # Add three compact Fresnel-rimmed particles (r ~ 4.5 px => ~38 nm) directly on the strand
    true_centers = [(130.0, float(256.0 + 28.0 * math.sin(2.0 * math.pi * 130.0 / 900.0))),
                    (260.0, float(256.0 + 28.0 * math.sin(2.0 * math.pi * 260.0 / 900.0))),
                    (390.0, float(256.0 + 28.0 * math.sin(2.0 * math.pi * 390.0 / 900.0)))]
    for cx, cy in true_centers:
        rr = np.hypot(xx - cx, yy - cy)
        contrast += 0.30 * np.exp(-0.5 * ((rr - 3.8) / 1.0) ** 2)
        contrast += 0.10 * np.exp(-0.5 * (rr / 2.5) ** 2)
        contrast -= 0.25 * np.exp(-0.5 * ((rr - 6.0) / 1.1) ** 2)

    raw = (base_counts * (1.0 - contrast)).astype(np.float32)
    pts = fp._particles(raw, px)
    assert len(pts) >= 3, f"Expected >=3 particles on strand, got {len(pts)}"

    half_n = 0.5 * (n - 1)
    det_xy = np.column_stack((pts[:, 0] / px + half_n, pts[:, 1] / px + half_n))
    matched = 0
    for cx, cy in true_centers:
        if np.min(np.hypot(det_xy[:, 0] - cx, det_xy[:, 1] - cy)) < 3.0:
            matched += 1
    assert matched == 3, f"Expected all 3 strand-riding particles recovered, matched {matched}/3"
    # Bare strand should not spawn a flood of false positives
    assert len(pts) <= 6, f"Too many false positives on bare lacey strand: {len(pts)}"


def test_solid_moat_sizing_vs_hollow_sizing():
    """A solid high-contrast core-shell-like particle with deep outer bright moat should not
    be shrunk by the full 0.6 px hollow-rim offset, while a hollow-rimmed particle keeps it."""
    rng = np.random.default_rng(11)
    n = 256
    px = 4.28
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    contrast = rng.normal(0.0, 0.004, size=(n, n)).astype(np.float32)

    # Particle A: solid core with deep bright moat (r = 2.6 px => ~22 nm)
    r_a = np.hypot(xx - 80.0, yy - 128.0)
    contrast += 0.30 * np.exp(-0.5 * (r_a / 1.8) ** 2) - 0.22 * np.exp(-0.5 * ((r_a - 3.3) / 0.9) ** 2)

    # Particle B: hollow ring (r = 5.5 px => ~47 nm)
    r_b = np.hypot(xx - 176.0, yy - 128.0)
    contrast += 0.28 * np.exp(-0.5 * ((r_b - 5.2) / 0.9) ** 2) - 0.14 * np.exp(-0.5 * ((r_b - 7.2) / 0.9) ** 2)

    raw = (140000.0 * (1.0 - contrast)).astype(np.float32)
    pts = fp._particles(raw, px)
    assert len(pts) == 2
    pts = pts[np.argsort(pts[:, 0])]
    d_solid, d_hollow = pts[0, 2], pts[1, 2]
    assert d_solid >= 18.0, f"Solid moat-bounded particle over-shrunk: {d_solid:.2f} nm"
    assert 40.0 <= d_hollow <= 54.0, f"Hollow particle sizing drifted: {d_hollow:.2f} nm"


def test_linear_shift_rejects_uncorrelated_noise_and_accepts_shifted_pattern():
    rng = np.random.default_rng(99)
    n = 128
    a = rng.normal(0.0, 1.0, size=(n, n)).astype(np.float32)
    b_uncorr = rng.normal(0.0, 1.0, size=(n, n)).astype(np.float32)
    sa = fp._pad_spectrum(a)
    sb_u = fp._pad_spectrum(b_uncorr)
    _, q_u = fp._linear_shift(sa, sb_u, n=n, check_psr=True)
    assert q_u == 0.0, f"Uncorrelated noise should be rejected by PSR guard, got q={q_u}"

    # Shifted copy (+12 px in x, -8 px in y)
    b_shift = np.zeros_like(a)
    b_shift[0 : n - 8, 12:n] = a[8:n, 0 : n - 12]
    sb_s = fp._pad_spectrum(b_shift)
    sh, q_s = fp._linear_shift(sa, sb_s, n=n, check_psr=True)
    assert q_s > 15.0
    assert abs(sh[0] - (-12.0)) < 0.5 and abs(sh[1] - 8.0) < 0.5


def test_closed_fringe_distinguishes_a_particle_from_a_crossing():
    y, x = np.mgrid[-48:49, -48:49]
    candidate = np.array([[0.0, 0.0, 18.0, 1.0]])
    r = np.hypot(x, y)
    rim = 0.10 * np.exp(-((r - 8.5) ** 2)) - 0.10 * np.exp(-((r - 10.0) ** 2))
    crossing = 0.2 * np.exp(-(x**2)) + 0.2 * np.exp(-(y**2))
    np.testing.assert_array_equal(fp._closed_rims(rim, candidate, 1, 0.004), candidate)
    assert not len(fp._closed_rims(crossing, candidate, 1, 0.004))


def test_rim_refit_measures_the_whole_outline_when_carbon_cuts_a_fragment():
    # The fragment has a poor centroid and an apparent aspect of 1.88.
    # The intact edge is a 6-pixel circle. Recover it before filtering on shape.
    y, x = np.mgrid[-28:29, -28:29]
    radius = np.hypot(x, y)
    rim = 0.18 * np.exp(-((radius - 2.2) ** 2)) - 0.18 * np.exp(-((radius - 3.8) ** 2))
    px = 4.28
    fragment = np.array([[0.7 * px, -0.5 * px, 4 * px, 1.88]])
    point = fp._closed_rims(rim, fragment, px, 0.004)
    assert len(point) == 1
    assert np.linalg.norm(point[0, :2]) < 0.4 * px
    assert abs(point[0, 2] - 6 * px) < 0.5 * px
    assert point[0, 3] < 1.3
    assert len(fp._select([point], [np.zeros(2)], np.eye(2), np.zeros(2),
                          px, [20, 60], [1, 1.6])) == 1


def test_two_visible_tips_discriminate_rods_from_strand_fragments():
    # The subtraction step can leave a 26 px fragment of an infinite strand.
    # Only the finite object has two end transitions in the original pixels.
    y, x = np.mgrid[-60:61, -60:61]
    for angle in (0.0, 0.48, 1.3):
        u = x * math.cos(angle) + y * math.sin(angle)
        v = y * math.cos(angle) - x * math.sin(angle)
        strand = 0.18 * (np.abs(v) < 3.0)
        rod = strand * (np.abs(u) < 13.0)
        clean = fp._fast_gauss_05(rod)
        assert len(fp._web_rods(fp._fast_gauss_05(strand), clean, 4.28, 0.004)) == 0
        found = fp._web_rods(clean, clean, 4.28, 0.004)
        assert len(found) == 1
        x0, y0, width, ratio = found[0]
        assert math.hypot(x0, y0) < 2
        assert 4.28 * 4.5 <= width <= 4.28 * 7.5
        assert 3.5 <= ratio <= 6.0
