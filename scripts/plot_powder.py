"""Plot the same camera region before and after fitting and the paired powder results."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

from autotem.paths import REPO_ROOT
from autotem.transfer_study import index_mixture, localization_f1

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

SOURCE = REPO_ROOT / "results/mixture_study"
INK = "#161c23"
TEAL = "#006859"


def plot(destination, study="outlines"):
    field = json.loads((SOURCE / "example/field.json").read_text())
    fits = field["figure"]
    px = field["pitch_nm"]
    with np.load(SOURCE / "example/survey.npz", allow_pickle=False) as d:
        image = d["frames"][fits["tile"] - 1].astype(float)
    image /= np.median(image[::4, ::4])
    center = np.array(fits["center_px"])
    axis = np.array(fits["axis"])
    normal = np.array([-axis[1], axis[0]])
    folder = SOURCE / "alignment" if study == "alignment" else SOURCE
    records = index_mixture(json.loads((folder / "layout_7.json").read_text()))

    plt.rcParams.update({"font.size": 8.8, "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.25, 1.68), facecolor="white")
    halo = [patheffects.withStroke(linewidth=2.3, foreground="#101720"), patheffects.Normal()]
    for i, label in enumerate(("(a) Camera image", "(b) Fitted rod")):
        ax = fig.add_axes((0.002 + 0.311 * i, 0.04, 0.30, 0.79))
        ax.imshow(image, cmap="gray", vmin=0.72, vmax=1.28, interpolation="nearest")
        ax.set_xlim(center[0] - 35, center[0] + 35)
        ax.set_ylim(center[1] + 21.5, center[1] - 21.5)
        ax.set_title(label, loc="left", fontsize=9.4, pad=3.5)
        ax.axis("off")
        if i:
            half = fits["length_px"] / 2
            for end in (-1, 1):
                tip = center + end * half * axis
                line = np.array([tip - 5.2 * normal, tip + 5.2 * normal])
                ax.plot(*line.T, lw=1.45, color="#ffdc53", path_effects=halo, solid_capstyle="butt")
            ax.plot(*center, marker="+", ms=6.5, mew=1.2, color="#ffdc53", path_effects=halo)
        x, y = center + [-31.5, 18.0]
        ax.plot([x, x + 50 / px], [y, y], lw=1.8, color="white", path_effects=halo, solid_capstyle="butt")
        ax.text(x + 25 / px, y - 1.9, "50 nm", color="white", path_effects=halo, fontsize=7.6, ha="center")

    ax = fig.add_axes((0.691, 0.186, 0.299, 0.626))
    ax.set_xlim(0, 1.035)
    ax.set_ylim(-0.4, 1.4)
    ax.spines[["right", "left", "top"]].set_visible(False)
    ax.set_yticks([1, 0], ["8 nm", "40 nm"])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(axis="x", length=2, pad=2)
    ax.grid(axis="x", color="#d7dbe0", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.text(0.628, 0.862, "(c) Mean F₁ by film thickness", fontsize=9.4)
    for y, film in [(1, 8), (0, 40)]:
        vals = [mean(localization_f1(r["check_details"]) for r in records[v]
                     if r["thickness_nm"] == film) for v in ("previous", "revised")]
        ax.plot(vals, [y, y], color="#919ba1", linewidth=1.5)
        for i, (val, color) in enumerate(zip(vals, (INK, TEAL))):
            ax.scatter(val, y, s=26, marker="o" if not i else "s", edgecolors=color,
                       facecolors=color if i else "white", linewidths=1, zorder=3)
            ax.text(val + (0.045 if i else -0.045), y, f"{val:.2f}", va="center",
                    ha="left" if i else "right", size=8.5, color=color)

    destination.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(destination, dpi=300, pad_inches=0, metadata={"Creator": "AutoTEM"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs/figures/powder.png")
    parser.add_argument("--study", choices=("outlines", "alignment"), default="outlines")
    args = parser.parse_args()
    plot(args.out, args.study)
