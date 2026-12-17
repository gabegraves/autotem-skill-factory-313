"""Known geometric answers for a rotated, reflected camera and imperfect stage."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from autotem.compliance import MicroscopeProxy, check_skill_file
from autotem.paths import REPO_ROOT
from skills import raster_count as rc


def test_linear_registration_does_not_wrap_large_shifts():
    raw = np.random.default_rng(4).normal(size=(512, 512)).astype(np.float32)
    moved = ndimage.shift(raw, (56, -282), order=1, mode="constant")
    shift, q = rc._linear_shift(rc._pad_spectrum(raw), rc._pad_spectrum(moved))
    assert q > 10
    np.testing.assert_allclose(shift, [282, -56], atol=0.2)


def test_axis_calibration_allows_reflection_and_different_gains():
    matrix = np.array([[0.6, 0.8], [0.8, -0.6]])
    commands = np.array([1200, -900])
    physical = (commands * [0.7, 0.91])[:, None] * matrix
    rotation, gains = rc._calibrate(physical, commands)
    np.testing.assert_allclose(gains, [0.7, 0.91])
    np.testing.assert_allclose(rotation, matrix)
    with pytest.raises(ValueError, match="axes"):
        rc._calibrate([[1000, 0], [-1100, 10]], commands)


def test_stitched_count_excludes_outside_centers_and_preserves_close_neighbors():
    mask = np.ones((100, 100), bool)

    def tile(x, points):
        return rc._Tile(np.array([x, 0.0]), 1.0, mask, np.array([[p - x, 0, 3, 10] for p in points]))

    fields = [tile(-30, [-65, 0, 2]), tile(30, [0.4, 2.2, 60, 72])]
    lo, hi = np.array([-60, -42]), np.array([65, 42])
    assert rc._coverage(fields, np.eye(2), lo, hi) == 1
    assert rc._coverage(fields[:1], np.eye(2), lo, hi) < 0.7
    assert rc._stitch(fields, np.eye(2), lo, hi) == (3, 5, 2)


class Stage:
    def __init__(self):
        self.position = SimpleNamespace(x=0.0, y=0.0)
        self.center = np.zeros(2)
        self.direction = np.zeros(2)

    def relative_move(self, pos):
        desired = np.array([pos.x, pos.y]) * 1e9
        direction = np.sign(desired)
        reversed_axis = self.direction * direction < 0
        self.center += desired * [0.76, 0.82] - direction * reversed_axis * np.minimum(
            38, np.abs(desired) * 0.3
        )
        self.direction = np.where(direction, direction, self.direction)
        self.position.x += pos.x
        self.position.y += pos.y

    def absolute_move(self, pos):
        self.position = pos


def microscope(points):
    # Draw Gaussians in camera coordinates. Deliberately omit a magnification control.
    stage = Stage()
    sensor = np.array([[0.6, 0.8], [0.8, -0.6]])
    rng = np.random.default_rng(127)

    def camera(_, n, exposure):
        px = 3072 / n
        coords = np.rint((points - stage.center) @ sensor / px + (n - 1) * 0.5).astype(int)
        inside = np.all((coords >= 0) & (coords < n), axis=1)
        image = np.zeros((n, n), np.float32)
        x, y = coords[inside].T
        image[y, x] = 1
        image = 1 - 6 * ndimage.gaussian_filter(image, 2.4)
        raw = 100000 * image + rng.normal(0, 150, image.shape)
        meta = SimpleNamespace(binary_result=SimpleNamespace(pixel_size=SimpleNamespace(x=px * 1e-9)))
        return SimpleNamespace(data=raw, metadata=meta)

    return SimpleNamespace(
        acquisition=SimpleNamespace(acquire_camera_image=camera),
        specimen=SimpleNamespace(stage=stage),
        optics=SimpleNamespace(
            intensity=0.45, focusing=SimpleNamespace(tem=SimpleNamespace(defocus=0.0))
        ),
    )


def test_dense_exterior_does_not_change_count_and_stage_restores():
    assert check_skill_file(REPO_ROOT / "skills/raster_count.py", expected_task="raster_count").ok
    rng = np.random.default_rng(66)
    # 75 isolated interior particles, surrounded by a denser unrelated population.
    obj = rng.uniform([-580, -880], [1180, 880], (75, 2))
    exterior = rng.uniform(-2900, 2900, (1250, 2))
    exterior = exterior[np.any(np.abs(exterior - [300, 0]) > 1080, axis=1)]
    m = microscope(np.vstack([obj, exterior]))
    run = rc.run(MicroscopeProxy(m), region_nm=[1300, 1000, -700, -1000])
    assert run["reliable"], run
    assert run["diagnostics"]["duplicates"] > 10
    assert abs(run["count"] - len(obj)) <= 3, run
    assert m.specimen.stage.position.x == 0 and m.specimen.stage.position.y == 0
    assert m.optics.intensity == 0.45 and m.optics.focusing.tem.defocus == 0


def test_blank_images_cannot_fabricate_registration_and_settings_are_restored():
    m = microscope(np.empty((0, 2)))
    with pytest.raises(ValueError, match="texture"):
        rc.run(MicroscopeProxy(m), region_nm=[0, 0, 2000, 2000])
    assert m.specimen.stage.position.x == 0 and m.specimen.stage.position.y == 0
    assert m.optics.intensity == 0.45 and m.optics.focusing.tem.defocus == 0
    assert rc.run(m, region_nm=[0, 0, 0, 2])["count"] == 0
    with pytest.raises(ValueError, match="finite"):
        rc.run(m, region_nm=[0, np.nan, 1, 2])


@pytest.mark.parametrize("sigma", [2.4, 4.5, 7.0, 10.0])
def test_large_particles_on_coarse_detector_levels_are_merged_once(sigma):
    # Two independent samplings of a known 7 x 7 array, across many subpixel phases.
    rng = np.random.default_rng(17)
    coords = np.stack(
        np.meshgrid(np.linspace(-600, 600, 7), np.linspace(-600, 600, 7)), axis=-1
    ).reshape(-1, 2)
    coords += rng.uniform(-30, 30, size=coords.shape)
    tiles = []
    for center in (np.array([-510.0, -70.0]), np.array([520.0, 95.0])):
        sensor = np.zeros((1024, 1024), np.float32)
        x, y = np.rint((coords - center) / 3 + 511.5).astype(int).T
        sensor[y, x] = 1
        raw = 100000 * (1 - 0.23 * 2 * np.pi * sigma**2 * ndimage.gaussian_filter(sensor, sigma))
        raw += rng.normal(0, 125, sensor.shape)
        frame = rc._prepare(raw, 3.0, center, 3.5, 100000.0)
        tiles.append(rc._detect(frame, min_radius_px=1.7))
    count, candidates, merged = rc._stitch(tiles, np.eye(2), np.full(2, -800.0), np.full(2, 800.0))
    assert candidates >= 90 and abs(count - 49) <= 2, (count, candidates, merged)
