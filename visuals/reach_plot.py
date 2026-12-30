"""Regenerate the first-contact diagram with python3 visuals/reach_plot.py."""

import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "visuals")]
from plots import Chart, INK, SUB, RULE, SEA, RUST
from visuals.reach_panel import panel


def rate(n, total):
    return str((100 * Decimal(int(n)) / int(total)).quantize(Decimal(".1"), rounding=ROUND_HALF_UP))


def car(diagram, x, y, filled):
    color = SEA if filled else "#607b8f"
    diagram.box(x - 26, y - 12, 52, 24, color, 7)
    diagram.box(x - 16, y - 10, 27, 20, "#fff", 4)
    diagram.box(x - 11, y - 9, 15, 18, color, 3)
    for top in (y - 8, y + 3):
        diagram.box(x - 26, top, 3, 5, "#fff", 1)


def render():
    block = panel()["All policies"]["S10"]
    n = block["stops"] * 200
    chart = Chart(
        710,
        "Where the first contact occurs at 10 m visibility",
        "Each row gives the share of platoons with first contact at each following position. "
        "The immediate follower occupies position 1. Green vehicles use speed advice.",
    )
    for x, t, b in [(67, "Follows advice", True), (323, "Original speed rule", False)]:
        car(chart, x, 98, b)
        chart.text(x + 41, 106, t, 23, INK)
    chart.text(1158, 106, f"{block['stops']} qualifying stops × 200 platoons", 23, SUB, "normal", "end")
    chart.line(40, 136, 1160, 136)
    chart.text(38, 177, "Drivers", 22, INK, "bold")
    chart.text(38, 205, "advised", 22, INK, "bold")
    chart.text(570, 171, "First contact by follower position (%)", 23, INK, "bold", "middle")
    chart.text(1088, 177, "No contact", 22, INK, "bold", "middle")
    chart.text(1088, 205, "in 120 s", 22, INK, "bold", "middle")
    x = [197 + 83 * i for i in range(10)]
    for i, px in enumerate(x):
        chart.text(px, 208, str(i + 1), 23, SUB, "bold", "middle")
    chart.line(40, 224, 1160, 224)
    chart.line(1003, 142, 1003, 683)
    for row, k in enumerate((0, 4, 5, 6, 10)):
        low = 226 + row * 91
        if row:
            chart.line(40, low, 1160, low)
        numbers = block["levels"][str(k)]["positions"]
        if sum(numbers) != n or numbers[11]:
            raise ValueError("Incomplete coverage or tied contact")
        label = "None" if not k else "All ten" if k == 10 else f"First {k}"
        chart.text(40, low + 54, label, 24, INK, "bold")
        for i, px in enumerate(x):
            c = numbers[i + 1]
            level = 100 * c / n
            car(chart, px, low + 25, i < k)
            if level > 0:
                chart.box(px - 31, low + 42, 62, 35, "#f9e6db" if level < 25 else RUST, 6)
            chart.text(
                px,
                low + 68,
                rate(c, n) if c else "0",
                23,
                "white" if level >= 25 else RUST if c else "#658191",
                "bold" if c else "normal",
                "middle",
            )
        chart.text(1088, low + 56, rate(numbers[0], n) + "%", 28, SEA, "bold", "middle")
    chart.save("reach")


if __name__ == "__main__":
    render()
