"""Plot cumulative outcomes and positions of first contact using the measured replay ticks."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "visuals")]
from fogspeed import queue as q, travel as tv
from plots import Chart, SEA, RUST, INK, RULE, SUB


def curves(trips, summary):
    """Track every platoon from the start of the approach to 120 seconds."""
    out = {}
    for a in tv.RULES:
        times = []
        for r in trips:
            if a not in r:
                continue
            if r["last"] + 1200 > 2400:
                raise ValueError("Incomplete follow-up")
            times.extend(t for t in r[a]["first"] if t >= 0)
        counts = summary[a]
        n = counts["qualifying"] * 200 - np.searchsorted(sorted(times), np.arange(2401), side="right")
        if n[-1] != counts["clear"][-1] or n[0] != counts["qualifying"] * 200:
            raise ValueError("Inconsistent contact timing")
        out[a] = n
    return out


def render():
    trips = tv.read()
    summary = q.report(q.read(), trips)["all"]
    c = curves(trips, summary)
    total = summary["ten"]["all"]
    title = "Where does the first contact occur as the queue forms?"
    chart = Chart(
        594,
        title,
        "The left chart tracks the share of qualifying stops without contact. "
        "The right chart gives the first following vehicle to strike the vehicle ahead after "
        "the recorded approach ends. Position 1 is immediately behind the test vehicle.",
    )
    for x, key, color in ((40, "Fixed speed", RUST), (273, "Speed matched to visibility", SEA)):
        chart.line(x, 98, x + 36, 98, color, 6)
        chart.text(x + 48, 106, key, 23, INK, "bold")
    chart.text(1158, 106, f"{len(trips):,} approaches × 200 platoons", 23, SUB, "normal", "end")
    chart.line(40, 132, 1160, 132)
    chart.text(40, 177, "Successful stop with no contact", 24, INK, "bold")
    chart.text(650, 177, "First contacts after the approach", 24, INK, "bold")
    left, bottom, width, height = 110, 488, 410, 266

    def y(value):
        return bottom - height * (value - 40.0) / 20.0

    for tick in (40, 45, 50, 55, 60):
        chart.line(left, y(tick), left + width, y(tick), RULE)
        chart.text(left - 12, y(tick) + 7, str(tick) + "%", 20, SUB, "normal", "end")
    for tick in range(0, 121, 20):
        chart.text(left + tick / 120 * width, bottom + 32, tick, 20, SUB, "normal", "middle")
    chart.text(316, 566, "Time since approach began (s)", 21, INK, "normal", "middle")
    for a, color in (("ten", SEA), ("fixed", RUST)):
        series = c[a] * 100 / total
        if a == "ten":
            start, end = (
                np.array(
                    [min(r["last"] for r in trips if a in r), max(r["last"] for r in trips if a in r)]
                )
                / 2400
            )
            chart.box(left + start * width, bottom - height, (end - start) * width, height, "#e9f0f488")
        if np.any((series < 40) | (series > 60)):
            raise ValueError("Update the chart limits")
        path = [f"M{left} {y(series[0]):.3f}"]
        for t in np.flatnonzero(np.diff(series)) + 1:
            path.append(f"H{left + t / 2400 * width:.3f}V{y(series[t]):.3f}")
        path.append(f"H{left + width}")
        chart.svg.append(
            f'<path d="{"".join(path)}" fill="none" stroke="{color}" stroke-width="4.5" stroke-linejoin="round"/>'
        )
        chart.dot(left + width, y(series[-1]), color, 6)
        chart.text(left + width + 12, y(series[-1]) + 8, f"{series[-1]:.1f}%", 21, color, "bold")
    chart.line(620, 166, 620, 556)
    left = 712
    top = bottom - height
    w = 440
    for tick in (0, 400, 800, 1200, 1600):
        v = bottom - tick / 1600 * height
        chart.line(left, v, left + w, v, RULE)
        chart.text(left - 12, v + 7, f"{tick:,}", 20, SUB, "normal", "end")
    for i in range(10):
        x = left + (i + 0.5) * w / 10.0
        chart.text(x, bottom + 32, str(i + 1), 20, SUB, "normal", "middle")
        for a, color, shift in (("fixed", RUST, -15), ("ten", SEA, 1)):
            value = summary[a]["after"][i]
            if value == 0:
                continue
            if value > 1600 or summary[a]["after"][-1]:
                raise ValueError("Update the position chart")
            h = value / 1600 * height
            chart.box(x + shift, bottom - h, 14, h, color)
    chart.text(922, 566, "Position behind the test vehicle", 21, INK, "normal", "middle")
    chart.save("queue")


if __name__ == "__main__":
    render()
