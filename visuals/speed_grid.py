"""Draw the paired speed outcomes. Run python3 visuals/speed_grid.py speed.pdf."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fogspeed import cohort

LABELS = dict(zip(cohort.POLICIES, ("Alpamayo 1.5", "UniAD", "LTF", "DrivoR")))
STYLES = {
    "No speed failure": ("#087C6D", "o"),
    "Stop": ("#C76307", "s"),
    "Too fast": ("#BA262D", "^"),
    "Both": ("#652679", "D"),
    "Ended before 4 s": ("#505761", "x"),
}


def status(score):
    if not score["assessed"]:
        if score["stop"] or score["fast"]:
            raise ValueError("An early exit also met a failure criterion")
        return "Ended before 4 s"
    if score["stop"]:
        return "Both" if score["fast"] else "Stop"
    return "Too fast" if score["fast"] else "No speed failure"


def positions(rows):
    selected = [r for r in rows if r["phase"] == "confirm"]
    cohort.check(selected, phases=["confirm"])
    marks = {}
    for r in selected:
        key = (r["policy"], r["arm"], r["fog"], r["seed"], r["street"])
        marks[key] = status(cohort.events(r))
    return marks


def draw(marks, output):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    width, height = 252, 137
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    ink, layer = "#182C39", "#006D5F"

    def label(x, y, value, color=ink, align="center", weight="normal", size=7.5):
        ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center", fontweight=weight)

    def marker(x, y, name, scale=1.0):
        color, mark = STYLES[name]
        ax.add_line(
            Line2D(
                [x],
                [y],
                color=color,
                linestyle="none",
                marker=mark,
                markersize=(2.7 if mark != "D" else 2.48) * scale,
                markeredgewidth=(0.7 if mark == "x" else 0),
            )
        )

    for x, name in zip((4, 73, 104, 147, 180), STYLES):
        marker(x, 6, name, 1.8)
        label(x + 5, 6, name, align="left")
    center = (102, 134, 166, 201, 234)
    label(134, 18, "Conventional fog", "#116AB6", weight="bold", size=8)
    label(217, 18, "Calibrated fog", "#5046B7", weight="bold", size=8)
    for x, fog in zip(center, cohort.FOG):
        label(x, 28, fog.lstrip("SLF") + " m")
    label(1, 28, "Policy", align="left", weight="bold")
    for j in range(5):
        ax.plot([0, 252], [34 + 25.4 * j] * 2, color="#A6B5BE", lw=0.48)
    ax.plot([183.5, 183.5], [13, 135.6], color="#B6C3CB", lw=0.5)
    filled = set()
    for j, (model, name) in enumerate(LABELS.items()):
        mid = 46.7 + 25.4 * j
        label(1, mid, name, align="left", weight="bold", size=7.2)
        for a, (arm, caption) in enumerate((("orig", "Original"), ("g8", "FogSpeed"))):
            y = mid + (a - 0.5) * 11.5
            label(83, y, caption, color=layer if a else ink, align="right", weight="normal", size=7.25)
            for x, fog in zip(center, cohort.FOG):
                for k, seed in enumerate("FG"):
                    for i, street in enumerate(cohort.NINE):
                        key = model, arm, fog, seed, street
                        marker(x + (i - 4) * 3.30, y + (k - 0.5) * 3.9, marks[key])
                        filled.add(key)
    if len(filled) != 720 or filled != set(marks):
        raise ValueError("Incomplete plot")
    fig.savefig(output, metadata={"Title": "Paired speed outcomes in fog"})
    plt.close(fig)


def test():
    assert [status(dict(stop=i & 1, fast=i & 2, assessed=i < 4)) for i in range(5)] == list(STYLES)
    try:
        status(dict(stop=True, fast=False, assessed=False))
    except ValueError:
        pass
    else:
        raise AssertionError("Stop before 4 s was hidden")
    print("PASS isolated and simultaneous speed failures, early exits and missing measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    test()
    if args.output:
        values = positions(cohort.read(args.source))
        for policy in LABELS:
            for condition in ("orig", "g8"):
                print(
                    policy,
                    condition,
                    Counter(value for key, value in values.items() if key[:2] == (policy, condition)),
                )
        draw(values, args.output)
        print("PASS paired configuration and placement of all 720 runs")
