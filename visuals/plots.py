"""Render all three README charts directly from the released records."""

import math
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fogspeed.control import safe_speed, target_speed
from fogspeed.metrics import calibration, tally
from fogspeed.records import chamber, runs
from fogspeed.report import LABELS, select

INK, SUB, RULE = "#102c3c", "#455f70", "#dde7ea"
SEA, RUST, BLUE = "#087c6d", "#b45321", "#436288"
ART = ROOT / "assets"


class Chart:
    def __init__(self, height, title, desc):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
            f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',
            '<g font-family="Arial,Helvetica,sans-serif" style="font-variant-numeric:tabular-nums">',
        ]
        self.box(1, 1, 1198, height - 2, "#fff", 20, stroke=RULE)
        self.text(40, 55, title, 34, INK, "bold")

    def text(self, x, y, label, size=23, color=SUB, weight="normal", anchor="start"):
        self.svg.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    def box(self, x, y, w, h, color, radius=0, stroke="none"):
        if w < 0 or h < 0:
            raise ValueError("Negative rectangle dimensions")
        self.svg.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{color}" rx="{radius}" stroke="{stroke}" stroke-width="2"/>'
        )

    def line(self, x, y, u, v, color=RULE, w=1.5, dash="none"):
        self.svg.append(
            f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" '
            f'stroke-width="{w}" stroke-dasharray="{dash}"/>'
        )

    def dot(self, x, y, color, r=7):
        self.svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="white" stroke-width="1.6"/>'
        )

    def save(self, name):
        ART.mkdir(exist_ok=True)
        (ART / (name + ".svg")).write_text("\n".join(self.svg + ["</g></svg>", ""]), encoding="utf8")


def ablation(rows):
    arms = ("original", "observer", "layer")
    stats = [tally(select(rows, suite="held", arm=a)) for a in arms]
    s = Chart(
        451,
        "Driving failures on empty streets and near a stopped car",
        "Alpamayo 1.5 on nuScenes. Each bar starts at zero and spans the fraction of runs with this outcome.",
    )
    s.text(40, 92, "Alpamayo 1.5   /   nuScenes   /   Held-out seeds", 23)
    s.text(1157, 92, "Runs with failure  /  runs tested", 22, anchor="end")
    columns = [
        ("stop", "Needless stop"),
        ("fast", "Too fast"),
        ("lateral", "Lateral failure"),
        ("collision", "Collision"),
    ]
    s.line(38, 117, 1162, 117)
    s.text(40, 159, "Configuration", 23, INK, "bold")
    for i, (_, title) in enumerate(columns):
        s.text(364 + 221 * i, 159, title, 23, INK, "bold", "middle")
    for j, (arm, stat, color) in enumerate(zip(arms, stats, (BLUE, RUST, SEA))):
        y = 217 + 73 * j
        if j == 2:
            s.box(20, y - 34, 1160, 68, "#eaf8f5", 11)
        s.text(40, y + 8, LABELS[arm], 23, color, "bold")
        for i, (field, _) in enumerate(columns):
            a, b = stat[field]
            x = 269 + 221 * i
            s.box(x, y - 8, 108, 16, "#e1e9ef", 4)
            if a:
                s.box(x, y - 8, 108 * a / b, 16, color, 2)
            s.text(x + 189, y + 8, f"{a}/{b}", 23, INK, "bold", "end")
    s.text(586, 427, "Empty streets", 21, SUB, "normal", "middle")
    s.text(1027, 427, "Stopped car", 21, SUB, "normal", "middle")
    s.line(915, 131, 915, 433)
    s.save("failures")


def traces(rows):
    s = Chart(
        505,
        "Speed on empty streets at 20 m visibility",
        "All 18 runs per configuration in calibrated fog. Each line ends at the last recorded step.",
    )
    s.text(40, 95, "Alpamayo 1.5   /   Calibrated fog   /   Nine streets, two seeds per street", 23)
    for i, (arm, color) in enumerate((("original", BLUE), ("layer", SEA))):
        subset = [r for r in select(rows, arm=arm, suite="held", fog="LF20") if r.empty]
        assert len(subset) == 18
        x0, x1 = 92 + i * 582, 562 + i * 582
        x = lambda t: x0 + t * (x1 - x0) / 12
        y = lambda v: 419 - v * 21.8
        s.text(x0, 151, LABELS[arm], 26, color, "bold")
        s.text(x1, 151, "Speed (m/s)", 21, SUB, anchor="end")
        for v in (0, 2, 4, 6, 8, 10):
            s.line(x0, y(v), x1, y(v))
            s.text(x0 - 14, y(v) + 7, v, 21, anchor="end")
        for t in (0, 3, 6, 9, 12):
            s.text(x(t), 449, t, 21, anchor="middle")
        for run in subset:
            points = " ".join(f"{x(t):.2f},{y(v):.2f}" for t, v in zip(run.times(), run.speed))
            assert max(run.speed) < 11.75
            s.svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                f'stroke-width="2.6" opacity=".52" stroke-linejoin="round"><title>'
                f"{run.street} · {run.seed}</title></polyline>"
            )
        s.line(x0, y(safe_speed(20)), x1, y(safe_speed(20)), RUST, 2.6, "6 4")
        s.text((x0 + x1) / 2, 483, "Time (s)", 22, anchor="middle")
    s.line(819, 87, 859, 87, RUST, 2.6, "6 4")
    s.text(872, 95, f"Safe speed  {safe_speed(20):.2f} m/s", 22, RUST, "bold")
    s.save("speeds")


def ratios():
    data = chamber()
    s = Chart(
        505,
        "Sight distance in simulated and real fog",
        "Each pair connects measurements by one observer in the same lighting. The shaded band spans ratios from 0.8 to 1.25.",
    )
    for x, key, name, color in [
        (40, "conventional", "Conventional", RUST),
        (454, "calibrated", "Calibrated", SEA),
    ]:
        err, passed, total = calibration(data, key)
        if key == "conventional":
            s.box(x, 84, 14, 14, color, 1, "white")
        else:
            s.dot(x + 7, 91, color, 8)
        s.text(x + 28, 99, f"{name}   {err:.0%} error   ·   {passed}/{total}", 22, color, "bold")
    s.box(875, 81, 30, 20, "#d1e7e9", 3)
    s.text(917, 99, "Within 0.8–1.25×", 22)
    for j, light in enumerate(dict.fromkeys(r["lighting"] for r in data)):
        records = sorted(
            (r for r in data if r["lighting"] == light), key=lambda r: -float(r["conventional"])
        )
        x0 = 40 + 393 * j
        pos = lambda value: x0 + math.log(value / 0.27) / math.log(2.4 / 0.27) * 333
        center = x0 + 166
        s.text(center, 158, light, 24, INK, "bold", "middle")
        s.box(pos(0.8), 181, pos(1.25) - pos(0.8), 214, "#d1e7e9")
        s.line(pos(1), 181, pos(1), 395, "#62848f", 1.8, "4 4")
        for i, record in enumerate(records):
            a, b = [pos(float(record[k])) for k in ("conventional", "calibrated")]
            y = 200 + 35 * i
            s.svg.append("<g><title>" + escape(record["observer"]) + "</title>")
            s.line(a, y, b, y, "#95a9b5", 2.6)
            s.box(a - 7, y - 7, 14, 14, RUST, 1, "white")
            if record["calibrated_upper_bound"] == "1":
                s.line(b - 14, y, b, y, SEA, 2)
                s.svg.append(
                    f'<path d="M{b - 12:.2f} {y - 6}l-6 6 6 6" stroke="{SEA}" '
                    'fill="none" stroke-width="2.5"><title>Upper bound</title></path>'
                )
            s.dot(b, y, SEA, 8)
            s.svg.append("</g>")
        s.line(x0, 395, x0 + 333, 395, "#7a919d")
        for v in (0.3, 0.5, 1, 2):
            s.text(pos(v), 426, v, 21, anchor="middle")
    s.text(600, 480, "Simulated sight distance  /  real sight distance", 23, INK, "bold", "middle")
    s.save("calibration")


if __name__ == "__main__":
    data = list(runs())
    ablation(data)
    traces(data)
    ratios()
