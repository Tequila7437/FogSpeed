"""Plot observed platoon success against action time relative to image capture."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fogspeed import timing_curve as c

BLUE = "#436288"
TEAL = "#087c6d"
INK = "#102c3c"


def curves(table):
    s = table["main"]
    x = np.asarray(table["seconds"])
    if not np.array_equal(x, c.TIMES / 20.0) or s["pairs"] != 64000:
        raise ValueError("Expected the full grid and all 64,000 pairs")
    keep = x >= -15.0
    left = np.flatnonzero(keep)[0]
    if s["at_start"][left] * 200 != s["replays"]:
        raise ValueError("The visible time window omits an earlier activation")
    y = {}
    for name in ("ten", "standard"):
        successes = np.asarray(s[name]["success"])
        if len(successes) != len(x) or not np.all(successes[:left] == successes[left]):
            raise ValueError("The start plateau is incomplete")
        rates = 100.0 * successes / s["pairs"]
        if not np.allclose(rates, s[name]["rate"], rtol=0, atol=1.0e-10):
            raise ValueError("Check the denominator")
        y[name] = rates[keep]
        if not np.all((y[name] >= 38.0) & (y[name] <= 60.0)):
            raise ValueError("Extend the vertical range")
    return x[keep], y


def render(x, y):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#5b717e",
            "axes.linewidth": 0.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "FogSpeed",
        }
    )
    fig = plt.figure(figsize=(3.49, 1.96))
    ax = fig.add_axes([0.148, 0.208, 0.813, 0.752])
    ax.set(
        xlim=(-15.0, 2.0), ylim=(38.0, 60.0), yticks=range(40, 61, 5), xticks=[-15, -12, -9, -6, -3, 0, 2]
    )
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d8e1e6", lw=0.45)
    ax.tick_params(width=0.55, length=2.5, pad=2.0)
    ax.set_xlabel("Action time relative to image capture (s)", labelpad=2.0)
    ax.set_ylabel("Platoon success (%)", labelpad=2.0)
    for t, word, dx, ha in [(0.0, "Capture", -2.0, "right"), (0.7, "Report", -1.0, "left")]:
        ax.vlines(t, 38.0, 58.3, color="#7c909d", lw=0.75, ls=(0, (2, 2)))
        ax.annotate(
            word,
            (t, 58.65),
            xytext=(dx, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.8,
            color=INK,
        )
    for key, color, name, style in [
        ("standard", BLUE, "Standard", (0, (4, 2))),
        ("ten", TEAL, "FogSpeed", "-"),
    ]:
        series = y[key]
        (line,) = ax.plot(x, series, lw=1.7, color=color, ls=style)
        if not np.array_equal(line.get_ydata(), series):
            raise ArithmeticError("The plotted series differs from the raw data")
        ax.annotate(
            name,
            (-14.65, series[0]),
            xytext=(0, -3.1),
            textcoords="offset points",
            color=color,
            fontsize=8.3,
            fontweight="bold",
            ha="left",
            va="top",
        )
    for sec in (-6.0, -3.0, 0.0, 0.7):
        level = y["ten"][x.tolist().index(sec)]
        ax.plot(sec, level, "o", ms=4.4, mec="white", mew=0.65, color=TEAL, zorder=5)
        if sec < 0:
            ax.annotate(
                f"{level:.1f}",
                (sec, level),
                xytext=(1.0, 4.3),
                textcoords="offset points",
                color=TEAL,
                fontweight="bold",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [*ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]
    boxes = [(tag.get_text(), tag.get_window_extent(renderer)) for tag in labels]
    for j, (label, box) in enumerate(boxes):
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError(("Clipped label", label, box.bounds))
        for other, rect in boxes[:j]:
            if box.overlaps(rect):
                raise ValueError(("Overlapping labels", label, other))
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", type=Path, default=[ROOT / "assets/offset.svg"])
    r = p.parse_args()
    fig = render(*curves(c.report(c.a.read())))
    for file in r.files:
        info = {"Creator": "FogSpeed"}
        if file.suffix == ".pdf":
            info["CreationDate"] = None
        if file.suffix == ".svg":
            info["Date"] = None
        fig.savefig(file, metadata=info, dpi=600)
        if file.suffix == ".svg":
            lines = file.read_bytes().splitlines()
            file.write_bytes(b"".join(s.rstrip() + b"\n" for s in lines))
    plt.close(fig)


if __name__ == "__main__":
    main()
