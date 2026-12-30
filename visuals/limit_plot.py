"""Plot the distance covered by the followers and the share of contact-free stops."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fogspeed import limits as trial, fixed_comparison as benchmark

BLUE = "#436288"
TEAL = "#087c6d"
RUST = "#b45321"
INK = "#102c3c"


def points(summary):
    n = summary["approaches"] * 200
    good = summary["qualifying"] * 200
    if not 0 < good <= n or set(summary["limits"]) != set(trial.RULES):
        raise ValueError("Incomplete speed rules")
    out = {}
    for rule, r in summary["limits"].items():
        if not 0 <= r["no_contact"] <= good or not np.isfinite(r["meters"]) or r["meters"] <= 0:
            raise ValueError("Invalid outcome")
        out[rule] = (r["meters"], 100 * r["no_contact"] / n)
    return out


def boundary(values):
    """Trace the best expected success rate using common probabilities."""
    points = [values[name] for name in benchmark.OPTIONS]
    if len(set(points)) < 2:
        raise ValueError("Expected distinct speed settings")
    choices = np.array(points)
    x, y = values["ten"]

    # For a fixed travel distance the extreme point uses one or two options.
    def upper(i, targets):
        mats = np.repeat(choices[None, :, :], len(targets), axis=0)
        return benchmark.best(mats[:, :, i], mats[:, :, 1 - i], np.asarray(targets))[0]

    series = np.unique(choices[:, 0])
    top = upper(0, series)
    matched_distance = upper(0, [x])[0]
    matched_success = upper(1, [y])[0]
    if not np.isfinite([matched_distance, matched_success]).all():
        raise ValueError("A matching mixture is unavailable")
    return series, top, (x, matched_distance), (matched_success, y)


def render(data):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#5b717e",
            "axes.linewidth": 0.6,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "FogSpeed",
        }
    )
    fig = plt.figure(figsize=(7.16, 3.02))
    for i, (mode, title) in enumerate(
        zip(trial.LAWS, ["(a) Intelligent driver model", "(b) Improved intelligent driver model"])
    ):
        xy = points(data[mode])
        ax = fig.add_axes([(0.53 + 3.38 * i) / 7.16, 0.43 / 3.02, 3.05 / 7.16, 2.22 / 3.02])
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d8e1e6", lw=0.45)
        ax.tick_params(width=0.55, length=2.5, pad=2.5)
        ax.set_title(title, pad=5)
        ax.set(xlim=(22, 53), ylim=(25, 63), xticks=[25, 30, 35, 40, 45, 50], yticks=range(30, 61, 5))
        ax.set_xlabel("Mean distance per follower in 8 s (m)", labelpad=2)
        if not i:
            ax.set_ylabel("Platoon success over 120 s (%)", labelpad=2)
        series = sorted((*trial.GRID, *trial.VIS), key=lambda name: xy[name][0])
        for key in [*series, *trial.REF]:
            x, y = xy[key]
            if not (22 < x < 53 and 25 < y < 63):
                raise ValueError(f"Expand axes for {key} at {x}, {y}")
        xs, ys, matched_x, matched_y = boundary(xy)
        ax.plot(xs, ys, ls=(0, (4, 2)), color=BLUE, lw=1.1, zorder=2)
        ax.plot(
            *zip(*[xy[k] for k in series]),
            ls="none",
            marker="o",
            ms=4,
            mec="white",
            mew=0.55,
            color=BLUE,
            zorder=3,
        )
        x, y = xy["ten"]
        for point, end_gap in [(matched_y, 2.6), (matched_x, 0.0)]:
            ax.annotate(
                "",
                point,
                xytext=(x, y),
                arrowprops=dict(arrowstyle="<->", shrinkA=4.2, shrinkB=end_gap, color=TEAL, lw=1.0),
                zorder=6,
            )
        ax.annotate(
            f"{x - matched_y[0]:.2f} m",
            ((x + matched_y[0]) / 2, y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEAL,
            fontsize=8.4,
            fontweight="bold",
        )
        ax.annotate(
            f"{y - matched_x[1]:.1f} pp",
            (x, (y + matched_x[1]) / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=TEAL,
            fontsize=8.4,
            fontweight="bold",
        )
        for key, marker, color in [("ten", "D", TEAL), ("fixed", "s", RUST)]:
            ax.plot(*xy[key], marker=marker, ms=6, mec="white", mew=0.6, color=color, zorder=4)
        for rule, label, offset, align, color in [
            ("ten", "Visibility-based advice", (6, 0), "left", TEAL),
            ("fixed", "Fixed per driver", (-18, -30), "right", RUST),
            ("2.5", "2.5 m/s", (-3, -17), "right", BLUE),
            ("20", "3.65 m/s", (-10, -12), "right", BLUE),
            ("6.5", "6.5 m/s", (-1, -19), "center", BLUE),
        ]:
            ax.annotate(
                label,
                xy[rule],
                xytext=offset,
                textcoords="offset points",
                fontsize=8.6,
                color=color,
                ha=align,
                va="center",
                zorder=6,
                arrowprops=None
                if rule == "ten"
                else dict(arrowstyle="-", color=color, lw=0.55, shrinkA=1.2, shrinkB=3.6),
                fontweight="bold" if rule in trial.REF else "normal",
            )
    return fig


def load():
    data = trial.read()
    result = {}
    for mode in trial.LAWS:
        rows = [x for x in data if x["law"] == mode]
        expected = set(trial.co.POLICIES)
        if (
            len(rows) != 320
            or {x["policy"] for x in rows} != expected
            or len(trial.ff.to_index(rows)) != 320
        ):
            raise ValueError("Unpaired approaches")
        result[mode] = trial.summarize(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", default=[ROOT / "assets" / "limits.svg"])
    args = parser.parse_args()
    fig = render(load())
    for file in args.files:
        meta = (
            {"Creator": "FogSpeed", "Date": None}
            if file.suffix == ".svg"
            else ({"Creator": "FogSpeed", "CreationDate": None} if file.suffix == ".pdf" else {})
        )
        if file.suffix in {".png", ".tiff"}:
            fig.savefig(file, dpi=600)
        else:
            fig.savefig(file, metadata=meta)
        if file.suffix == ".svg":
            svg = file.read_bytes().splitlines()
            file.write_bytes(b"".join(row.rstrip() + b"\n" for row in svg))
    plt.close(fig)
