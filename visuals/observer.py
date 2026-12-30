"""Plot reliability and distance profiles from the released road-image bins."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fogspeed.reliability import ece

WEATHER = [
    ("dense", "Dense fog", "#087c6d", "o"),
    ("light", "Light fog", "#b45321", "s"),
    ("clear", "Clear", "#436288", "^"),
]
INK = "#102c3c"


def load(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def render():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.3,
            "axes.edgecolor": "#5b717e",
            "axes.linewidth": 0.6,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "FogSpeed",
        }
    )
    rel, dist = load("reliability"), load("distance")
    fig = plt.figure(figsize=(7.16, 1.98))
    width, height = 1.33, 1.34
    axes = [
        fig.add_axes((x / 7.16, 0.405 / 1.98, width / 7.16, height / 1.98))
        for x in [0.43, 2.20, 3.97, 5.74]
    ]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.45, color="#d9e1e6")
        ax.tick_params(width=0.55, length=2.5, pad=2.5)
        ax.spines[["right", "top"]].set_visible(False)
    for i, (weather, name, color, marker) in enumerate(WEATHER):
        ax = axes[i]
        rows = [r for r in rel if r["weather"] == weather]
        assert np.array_equal([int(r["bin"]) for r in rows], np.arange(10))
        x, y, n, lo, hi = [
            np.asarray([float(r[k]) for r in rows])
            for k in ("probability", "frequency", "n", "lower_ci", "upper_ci")
        ]
        ax.plot([0, 1], [0, 1], color="#657b8c", lw=1.1, ls=":")
        ax.vlines(x, lo, hi, color=color, alpha=0.7, lw=0.95)
        ax.scatter(
            x, y, s=np.sqrt(n) * 3.2, marker=marker, color=color, edgecolors="white", lw=0.45, zorder=3
        )
        ax.set_xlim(-0.045, 1.035)
        ax.set_ylim(-0.045, 1.055)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_title(f"({chr(97 + i)}) {name}", color=color, fontweight="bold", pad=5)
        ax.text(
            0.99,
            0.105,
            f"ECE {ece(rows):.3f}",
            transform=ax.transAxes,
            fontsize=8.0,
            ha="right",
            va="center",
        )
        ax.set_xlabel("Predicted probability", labelpad=2)
        rr = [r for r in dist if r["weather"] == weather and int(r["upper"]) <= 90]
        assert [int(r["upper"]) for r in rr] == [20, 40, 60, 90]
        midpoints = [(int(r["lower"]) + int(r["upper"])) / 2 for r in rr]
        axes[3].plot(
            midpoints,
            [float(r["probability"]) for r in rr],
            color=color,
            lw=1.35,
            marker=marker,
            ms=5.2,
            mew=0.5,
            mec="white",
        )
    axes[0].set_ylabel("Observed frequency", labelpad=1)
    axes[3].set_title("(d) Cars ahead", fontweight="bold", pad=5)
    axes[3].set_xlim(0, 90)
    axes[3].set_xticks([0, 30, 60, 90])
    axes[3].set_ylim(0.25, 1.01)
    axes[3].set_yticks([0.3, 0.5, 0.7, 0.9])
    axes[3].set_ylabel("Mean probability", labelpad=1)
    axes[3].set_xlabel("Distance (m)", labelpad=2)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", default=[ROOT / "assets" / "observer.svg"])
    args = parser.parse_args()
    graphic = render()
    for file in args.paths:
        meta = (
            {"Date": None, "Creator": "FogSpeed"}
            if file.suffix == ".svg"
            else ({"CreationDate": None, "Creator": "FogSpeed"} if file.suffix == ".pdf" else {})
        )
        if file.suffix in {".png", ".tiff"}:
            graphic.savefig(file, dpi=600)
        else:
            graphic.savefig(file, metadata=meta)
        if file.suffix == ".svg":
            svg = file.read_bytes().splitlines()
            file.write_bytes(b"".join(row.rstrip() + b"\n" for row in svg))
    plt.close(graphic)
