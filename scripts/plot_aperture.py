"""Plot C2 errors on paired development starts. Run from the repository root."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root: Path, output: Path) -> None:
    data = root / "results/checked_2286959"
    builtin = json.loads((data / "vendor_c2.json").read_text())["tasks"]["center_c2_aperture"]["runs"]
    submitted = json.loads((data / "matched_c2.json").read_text())["runs"]
    # EDMORE aaf8d5f, tem_twin3/handlers.py defines C2_M = 20e-6 m per unit.
    nm = 20_000
    pairs = []
    for left, right in zip(builtin, submitted, strict=True):
        a, b = left["check_details"], right["check_details"]
        if left["seed"] != right["seed"] or a["start"] != b["start"]:
            raise ValueError("Centering routines require identical starting conditions")
        pairs.append((left["seed"], nm * b["end"], nm * a["end"], nm * a["start"]))
    seeds, final, control, initial = zip(*pairs)
    ink, green, rust = "#1a2733", "#006c63", "#aa481d"
    fig = plt.figure(figsize=(7.1, 1.78))
    ax = fig.add_axes([0.083, 0.247, 0.864, 0.602])
    ax.set_xscale("log")
    ax.set_xlim(2, 11100)
    ax.set_ylim(len(pairs) - 0.45, -0.55)
    ax.set_yticks(range(len(seeds)), seeds)
    ax.set_xticks([3, 10, 30, 100, 200, 500, 1000, 3000, 10000],
                  ["3", "10", "30", "100", "200", "500", "1,000", "3,000", "10,000"])
    ax.minorticks_off()
    ax.tick_params(axis="both", length=0, colors=ink, labelsize=8.7, pad=3)
    ax.spines[:].set_visible(False)
    ax.axvline(200, color=ink, linewidth=1, linestyle=(0, (2, 2)), zorder=2)
    for i, (_, end, other, start) in enumerate(pairs):
        ax.plot([end, start], [i, i], color="#a7b6bd", linewidth=0.8, zorder=1)
    for vals, marker, color, x, label in [
        (final, "o", green, 6.5, "AutoTEM"),
        (control, "s", rust, 680, "Built-in"),
        (initial, "D", ink, 6100, "Start"),
    ]:
        ax.scatter(vals, range(len(vals)), s=23, marker=marker, color=color, edgecolors="white", linewidth=0.4, zorder=3)
        ax.text(x, 1.05, label, transform=ax.get_xaxis_transform(), ha="center", fontsize=9.4, color=color, weight="bold")
    ax.text(200, 1.05, "200 nm limit", transform=ax.get_xaxis_transform(), ha="center", fontsize=9.2, color=ink)
    ax.text(-0.044, 1.05, "Seed", transform=ax.transAxes, ha="center", fontsize=9.2, color=ink)
    ax.set_xlabel("Distance from the true aperture center (nm, logarithmic scale)", labelpad=2, fontsize=9.4, color=ink)
    fig.savefig(output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures/aperture.png"))
    args = parser.parse_args()
    plot(Path.cwd(), args.out)
