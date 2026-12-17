"""Verify the two saved counting tiles offline and show the registered field in stage coordinates."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import map_coordinates

from autotem.evaluator import _load_skill_module
from autotem.paths import REPO_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle


def plot(source: Path, output: Path) -> None:
    rc, _ = _load_skill_module(REPO_ROOT / "skills/raster_count.py")
    record = json.loads((source / "record.json").read_text())
    diag = record["returned"]["diagnostics"]
    rotation = np.asarray(diag["camera_to_stage"])
    centers = np.asarray(diag["tile_centers_nm"])
    lower, upper = np.array(record["parameters"]["region_nm"]).reshape(2, 2)
    origin = (lower + upper) / 2
    raw = np.load(source / "tiles.npz", allow_pickle=False)["tiles"]
    images = record["frames"][-2:]
    tiles = []
    contrast = []
    for sensor, center, frame in zip(raw, centers, images, strict=True):
        level = float(np.percentile(sensor.reshape(512, 2, 512, 2).mean(axis=(1, 3))[::4, ::4], 85))
        data = rc._prepare(
            sensor, frame["stats"]["pixel_size_nm"], center, frame["stats"]["exposure_s"], level
        )
        contrast.append(data.image)
        tiles.append(rc._detect(data, min_radius_px=1.7))
    count, candidates, duplicates = rc._stitch(tiles, rotation, lower, upper)
    observed = (record["returned"]["count"], diag["candidates"], diag["duplicates"])
    if (count, candidates, duplicates) != observed:
        raise ValueError(f"Recorded {observed} vs reconstructed {(count, candidates, duplicates)}")
    # Paired ablation: clip each tile independently, leaving repeated detections in the sum.
    unmerged = sum(rc._stitch([t], rotation, lower, upper)[0] for t in tiles)
    print("Same fields without merging", unmerged)
    print("Recomputed", count, "from", candidates, "candidates and", duplicates, "matches across tiles")

    # Display only. Composite the measured intensities after removing their slow background.
    # The executable skill works on the aligned feature coordinates, never this rendering.
    xy = np.stack(np.meshgrid(np.arange(-2500, 2501, 3), np.arange(-1900, 1901, 3)), axis=-1)
    total = np.zeros(xy.shape[:2], dtype=np.float32)
    weight = np.zeros_like(total)
    outlines = []
    for tile, image in zip(tiles, contrast, strict=True):
        n = image.shape[0]
        coords = (xy + origin - tile.center) @ rotation / tile.pixel_nm + (n - 1) / 2
        idx = np.moveaxis(coords[:, :, ::-1], -1, 0)
        total += map_coordinates(image, idx, order=1, mode="constant")
        weight += np.all((coords >= 0) & (coords < n - 1), axis=-1)
        corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * tile.pixel_nm * n * 0.5
        outlines.append((corners @ rotation.T + tile.center - origin) / 1000)
    mosaic = np.ma.masked_where(weight == 0, total / np.maximum(weight, 1))

    def render(ax):
        ax.imshow(
            mosaic, extent=(-2.5, 2.5, -1.9, 1.9), origin="lower", cmap="gray_r", vmin=-0.021, vmax=0.021
        )
        ax.axis("off")

    dark = "#102630"
    teal = "#007867"
    fig = plt.figure(figsize=(12.0, 5.5), dpi=150, facecolor="white")
    left = fig.add_axes([0.025, 0.10, 0.49, 0.79])
    render(left)
    for bounds, color in zip(outlines, (teal, "#2560AE"), strict=True):
        left.add_patch(Polygon(bounds, closed=True, lw=1.6, fill=False, ec=color))
    left.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec="#ffd462", lw=2))
    zoom = fig.add_axes([0.53, 0.135, 0.33, 0.72])
    render(zoom)
    zoom.set(xlim=(-1, 1), ylim=(-1, 1))
    zoom.plot([0.32, 0.82], [-0.875, -0.875], lw=3, c="white")
    zoom.text(0.57, -0.82, "500 nm", ha="center", color="white", fontsize=10)
    fig.text(0.04, 0.92, "Registered camera fields", size=16, weight="bold", color=dark)
    fig.text(0.53, 0.92, "Inside the 2 µm square", size=16, weight="bold", color=dark)
    for i, (number, label) in enumerate(
        (
            (candidates, "Candidates"),
            (duplicates, "Pairs merged"),
            (count, "In region"),
            (record["check"]["true"], "Grader count"),
        )
    ):
        fig.text(
            0.878, 0.775 - 0.166 * i, str(number), color=teal if i == 2 else dark, size=19, weight="bold"
        )
        fig.text(0.878, 0.73 - 0.166 * i, label, color=dark, size=10)
    fig.text(
        0.04,
        0.055,
        "The colored edges mark the two fields. Yellow marks the requested region.",
        size=10,
        color=dark,
    )
    fig.text(0.98, 0.055, "EDMORE    /    Development seed 1", size=10, ha="right", color=teal)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("results/particle_study/current/capture/raster_count")
    )
    parser.add_argument("--out", type=Path, default=Path("results/tmp/registration.png"))
    args = parser.parse_args()
    plot(args.source, args.out)
