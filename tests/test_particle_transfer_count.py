"""Unit tests for physics-based multi-morphology counting in skills/raster_count.py."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from autotem.compliance import check_skill_file
from autotem.paths import REPO_ROOT
from skills import raster_count as rc


def _underfocus_from_phase(phi: np.ndarray, *, level: float = 86000.0, seed: int = 0) -> np.ndarray:
    """Synthesize a bright-field TEM underfocus micrograph from a projected phase/thickness map.

    Underfocus intensity combines weak mass-thickness attenuation (-mu * phi) with
    Fresnel phase contrast (+C * laplacian(phi)) plus Poisson-like readout noise.
    """
    rng = np.random.default_rng(seed)
    smooth_phi = ndimage.gaussian_filter(phi.astype(np.float32), 0.7)
    lap = ndimage.laplace(smooth_phi)
    norm = 1.0 - 0.08 * smooth_phi + 0.55 * lap
    raw = level * np.clip(norm, 0.25, 1.8) + rng.normal(0.0, 420.0, phi.shape).astype(np.float32)
    return raw.astype(np.float32)


def _draw_segment(canvas: np.ndarray, p1: tuple[float, float], p2: tuple[float, float], half_width: float, val: float) -> None:
    h, w = canvas.shape
    x1, y1 = p1
    x2, y2 = p2
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 < 1e-6:
        return
    pad = int(half_width) + 3
    xmin = max(0, int(min(x1, x2)) - pad)
    xmax = min(w, int(max(x1, x2)) + pad + 1)
    ymin = max(0, int(min(y1, y2)) - pad)
    ymax = min(h, int(max(y1, y2)) + pad + 1)
    yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
    t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / l2, 0.0, 1.0)
    dist2 = (xx - (x1 + t * vx)) ** 2 + (yy - (y1 + t * vy)) ** 2
    canvas[ymin:ymax, xmin:xmax] += np.where(dist2 <= half_width * half_width, val, 0.0)


def test_stage0_compliance_and_plot_registration_interface():
    rep = check_skill_file(REPO_ROOT / "skills/raster_count.py", expected_task="raster_count")
    assert rep.ok, rep.violations
    # Verify _prepare -> _detect -> _stitch signature compatibility with scripts/plot_registration.py
    rng = np.random.default_rng(7)
    raw = np.full((1024, 1024), 86000.0, dtype=np.float32) + rng.normal(0.0, 300.0, (1024, 1024)).astype(np.float32)
    level = float(np.percentile(raw.reshape(512, 2, 512, 2).mean(axis=(1, 3))[::4, ::4], 85))
    frame = rc._prepare(raw, 2.94, np.zeros(2), 3.5, level)
    assert frame is not None and frame.image.shape == (1024, 1024)
    tile = rc._detect(frame, min_radius_px=1.7)
    assert tile.pixel_nm == 2.94 and tile.mask.shape == (1024, 1024)
    count, candidates, duplicates = rc._stitch([tile], np.eye(2), np.array([-1000.0, -1000.0]), np.array([1000.0, 1000.0]))
    assert (count, candidates, duplicates) == (0, 0, 0)


def test_crossing_and_clipped_straight_needles_counted_once_at_true_midpoint():
    """Two tiles share three straight needles (two crossing, one clipped in tile 0) plus one outside."""
    px = 3.0
    # Needle definitions in stage nm: (center_x, center_y, length_nm, angle_deg)
    needles = [
        (-150.0, -100.0, 900.0, 22.0),   # inside box, crosses needle 1
        (-100.0, -80.0, 860.0, 118.0),   # inside box, crosses needle 0
        (350.0, 250.0, 820.0, 70.0),     # inside box, partially clipped in tile 0
        (-1250.0, 100.0, 780.0, 10.0),   # true center outside [-1000, 1000] box
    ]
    centers = [np.array([-500.0, 0.0]), np.array([500.0, 0.0])]
    tiles = []
    for idx, c in enumerate(centers):
        phi = np.zeros((1024, 1024), dtype=np.float32)
        for cx, cy, length_nm, ang_deg in needles:
            rad = np.deg2rad(ang_deg)
            ux, uy = np.cos(rad), np.sin(rad)
            p1_st = np.array([cx - 0.5 * length_nm * ux, cy - 0.5 * length_nm * uy])
            p2_st = np.array([cx + 0.5 * length_nm * ux, cy + 0.5 * length_nm * uy])
            p1_px = (p1_st - c) / px + 511.5
            p2_px = (p2_st - c) / px + 511.5
            _draw_segment(phi, tuple(p1_px), tuple(p2_px), half_width=3.0, val=0.65)
        raw = _underfocus_from_phase(phi, seed=10 + idx)
        level = float(np.percentile(raw.reshape(512, 2, 512, 2).mean(axis=(1, 3))[::4, ::4], 85))
        frame = rc._prepare(raw, px, c, 3.5, level)
        assert frame is not None
        tile = rc._detect(frame, min_radius_px=1.7)
        assert len(tile.segments) >= 2
        tiles.append(tile)

    lo, hi = np.array([-1000.0, -1000.0]), np.array([1000.0, 1000.0])
    count, cand, dup = rc._stitch(tiles, np.eye(2), lo, hi)
    assert count == 3, (count, cand, dup)
    assert dup >= 2, (count, cand, dup)


def test_bare_curved_lacey_web_with_y_junctions_produces_zero_particles():
    """A cellular curved support web with Y-junctions and zero particles must not fabricate counts."""
    px = 3.0
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
    # Build a smooth cellular web (Voronoi-like ridge network spanning the full frame)
    seeds = np.array(
        [
            [180, 190], [520, 160], [860, 210],
            [160, 520], [500, 500], [850, 540],
            [200, 860], [540, 840], [870, 860],
        ],
        dtype=np.float32,
    )
    d2 = (xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2
    d_sorted = np.sqrt(np.sort(d2, axis=-1))
    # Smooth ridges where distance to nearest two Voronoi centers nearly matches
    web = np.exp(-0.5 * ((d_sorted[..., 1] - d_sorted[..., 0]) / 4.2) ** 2)
    phi = 0.55 * web

    raw = _underfocus_from_phase(phi, seed=42)
    level = float(np.percentile(raw.reshape(512, 2, 512, 2).mean(axis=(1, 3))[::4, ::4], 85))
    frame = rc._prepare(raw, px, np.zeros(2), 3.5, level)
    assert frame is not None
    tile = rc._detect(frame, min_radius_px=1.7)
    count, _, _ = rc._stitch([tile], np.eye(2), np.array([-1000.0, -1000.0]), np.array([1000.0, 1000.0]))
    assert count == 0, f"Bare lacey web fabricated {count} detections"


def test_faceted_particles_on_lacey_web_counted_without_corner_splitting():
    """Square/triangular mass-thickness particles on a curved cellular web count once each."""
    px = 3.0
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
    seeds = np.array(
        [
            [180, 190], [520, 160], [860, 210],
            [160, 520], [500, 500], [850, 540],
            [200, 860], [540, 840], [870, 860],
        ],
        dtype=np.float32,
    )
    d2 = (xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2
    d_sorted = np.sqrt(np.sort(d2, axis=-1))
    web = np.exp(-0.5 * ((d_sorted[..., 1] - d_sorted[..., 0]) / 4.2) ** 2)
    phi = 0.55 * web

    # Place 5 compact square crystals (10x10 px = 30 nm) along the strands inside the central box
    cube_centers = [(350, 350), (680, 360), (340, 680), (690, 690), (520, 330)]
    for cx, cy in cube_centers:
        phi[cy - 5 : cy + 6, cx - 5 : cx + 6] += 0.65

    raw = _underfocus_from_phase(phi, seed=99)
    level = float(np.percentile(raw.reshape(512, 2, 512, 2).mean(axis=(1, 3))[::4, ::4], 85))
    frame = rc._prepare(raw, px, np.zeros(2), 3.5, level)
    assert frame is not None
    tile = rc._detect(frame, min_radius_px=1.7)
    count, _, _ = rc._stitch([tile], np.eye(2), np.array([-1000.0, -1000.0]), np.array([1000.0, 1000.0]))
    assert abs(count - len(cube_centers)) <= 1, f"Expected ~{len(cube_centers)} cubes, got {count}"


def test_segment_stitching_merges_fragmented_collinear_pieces():
    """Two collinear fragments from a crossing plus an overlapping tile copy merge into one rod."""
    mask = np.ones((100, 100), dtype=bool)
    # Rod along x from -400 to +400 nm (midpoint 0,0), split into two fragments in tile 0 and one clipped in tile 1
    seg0 = np.array([
        [-400.0, 0.0, -40.0, 0.0, 15.0, 20.0],
        [40.0, 0.0, 380.0, 0.0, 15.0, 20.0],
    ])
    seg1 = np.array([
        [-100.0, 2.0, 405.0, -1.0, 15.0, 22.0],
    ])
    t0 = rc._Tile(np.zeros(2), 3.0, mask, np.empty((0, 4)), segments=seg0)
    t1 = rc._Tile(np.zeros(2), 3.0, mask, np.empty((0, 4)), segments=seg1)
    count, cand, merged = rc._stitch([t0, t1], np.eye(2), np.array([-1000.0, -1000.0]), np.array([1000.0, 1000.0]))
    assert (count, cand, merged) == (1, 3, 2)


def test_rod_in_one_tile_cannot_erase_unrelated_peaks_in_the_other():
    mask = np.ones((512, 512), dtype=bool)
    # Reflected and offset fields. The first rod lies outside the box.
    rotation = np.array([[0.0, 1.0], [1.0, 0.0]])
    bars = rc._Tile(
        np.array([50.0, 0.0]), 3.0, mask, np.empty((0, 4)),
        segments=np.array([[0, 300, 0, 550, 5, 10]], dtype=float),
    )
    spots = rc._Tile(
        np.array([-40.0, 0.0]), 3.0, mask,
        np.array([[0, 40, 6, 10], [80, 40, 6, 11]], dtype=float),
    )
    lo, hi = np.array([-200, -200]), np.array([200, 200])
    assert rc._stitch([bars, spots], rotation, lo, hi) == (2, 3, 0)

    # The first peak now sits on the rod. Retain the off-axis peak only once.
    bars = bars._replace(segments=np.array([[0, -160, 0, 40, 5, 10]], dtype=float))
    for views in ([bars, spots], [spots, bars]):
        assert rc._stitch(views, rotation, lo, hi) == (2, 3, 1)
