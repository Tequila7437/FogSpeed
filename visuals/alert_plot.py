"""Build the first-report timing chart for the repository."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fogspeed import contact_curve as cc
from visuals.plots import Chart, INK, SUB, RULE, RUST, SEA


def render():
    data = cc.curves()
    p = data["all"]
    trials = [r for r in cc.a.read() if r["batch"] == 0]
    labels = [("report_time", RUST, "At first report"), ("start", SEA, "At start")]
    title = "What if drivers wait until the observer reports the car?"
    box = Chart(
        590,
        title,
        "First contacts relative to the observer's first report and the share of successful stops without contact. "
        "Each approach uses the same 200 platoons under both rules.",
    )
    box.text(
        40, 98, "All ten followers use the same speed advice. Only the time they act on it changes.", 24
    )
    box.line(40, 122, 1160, 122)
    box.text(40, 166, "First contact in the platoon", 28, INK, "bold")
    box.text(40, 203, f"{p['n']:,} replays of {p['stops']} successful stops", 22)
    n = len(trials) * 200
    box.text(649, 166, "Successful stop without contact", 28, INK, "bold")
    box.text(649, 203, f"{n:,} replays of all {len(trials)} approaches at 120 s", 22)
    box.line(614, 151, 614, 547)

    def x(t):
        return 108 + (t + 12) * 454 / 102

    def y(v):
        return 486 - 11.55 * v

    def pct(k, i):
        return 100 * p[k][i] / p["n"]

    for v in range(0, 21, 5):
        box.text(96, y(v) + 6, str(v) + "%", 19, SUB, "normal", "end")
        box.line(108, y(v), 563, y(v))
    for t in (-10, 0, 15, 30, 45, 60, 75, 90):
        box.text(x(t), 517, str(t).replace("-", "−"), 19, SUB, "normal", "middle")
    box.line(x(0), 245, x(0), 488, SUB, 1.8, "4 5")
    box.text(337, 560, "Time relative to first report (s)", 22, INK, "normal", "middle")
    for k, c, name in labels:
        d = f"M{x(-12):.2f},{y(0):.2f}"
        for t, v in zip(p["tick"], p[k], strict=True):
            d += f"H{x(t / 20):.2f}V{y(100 * v / p['n']):.2f}"
        d += f"H{x(90):.2f}"
        box.svg.append(
            f'<path d="{d}" stroke="{c}" stroke-width="4" fill="none" stroke-linejoin="round"/>'
        )
        offset = 30 if k == "report_time" else -12
        box.text(562, y(pct(k, -1)) + offset, f"{name}  {pct(k, -1):.1f}%", 21, c, "bold", "end")
    rate = pct("report_time", p["tick"].index(0))
    box.dot(x(0), y(rate), RUST, 6)
    box.text(x(0) + 14, y(rate) + 13, f"{rate:.1f}%", 22, RUST, "bold")
    box.text(649, 260, "Visibility", 21, INK, "bold")
    for j, (_, c, name) in enumerate(labels):
        box.text(889 + 193 * j, 260, name, 21, c, "bold", "middle")
    for i, g in enumerate(["10", "20", "40", "all"]):
        cy = 308 + 72 * i
        if g == "all":
            box.box(636, cy - 32, 533, 65, "#eff5f5", 8)
        total = 200 * sum(g == "all" or int(r["fog"][-2:]) == int(g) for r in trials)
        row = data[g]
        box.text(649, cy + 7, g + " m" if g != "all" else "All", 24, INK, "bold")
        for j, (k, c, _) in enumerate(labels):
            mid = 889 + 193 * j
            value = (row["n"] - row[k][-1]) / total
            box.text(mid, cy, f"{100 * value:.1f}%", 25, c, "bold", "middle")
            box.box(mid - 77, cy + 9, 154, 9, RULE, 4)
            box.box(mid - 77, cy + 9, 154 * value, 9, c, 4)
    box.save("alert")


if __name__ == "__main__":
    render()
