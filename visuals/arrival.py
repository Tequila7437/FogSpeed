"""Draw the measured loss of braking room in every real-time collision."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "visuals")]
from fogspeed import arrival, cohort
from plots import Chart, BLUE, INK, RULE, SEA, SUB, RUST

NAMES = dict(alpamayo="Alpamayo 1.5", uniad="UniAD", ltf="LTF", drivor="DrivoR")
RED = "#a33e3e"


def extract(results):
    cases = []
    for m, name in NAMES.items():
        block = results[m]
        if block["realtime"]["hits"] != len(block["collisions"]):
            raise ValueError("Missing collision")
        for row in block["collisions"]:
            if row["timing"] is None or row["timing"]["later"] is None:
                raise ValueError("Cannot plot an unobserved state")
            if row["clearance"] is None:
                raise ValueError("Missing paired clearance")
            cases.append((name, row))
    if not cases or {r["fog"] for _, r in cases} != {"LF40"}:
        raise ValueError("Unexpected visibility in the collision group")
    if len({(m, r["street"], r["seed"]) for m, r in cases}) != len(cases):
        raise ValueError("Duplicate collision")
    return cases


def draw(cases):
    columns = [
        ("capture", "Image at 0 s", BLUE),
        ("report", "Report at 0.7 s", RUST),
        ("later", "At 1.2 s", INK),
    ]
    pitch = 53
    height = 240 + pitch * len(cases)
    chart = Chart(
        height,
        f"Braking margins before {len(cases)} collisions with a stopped car",
        "The gap minus the braking distance at three moments, and the actual clearance "
        "in the paired run with a waypoint limit. Negative values mean that the gap is too short.",
    )
    chart.text(40, 96, "Calibrated fog at 40 m visibility", 24)
    chart.text(1160, 96, "Braking distance assumes 3 m/s²", 24, SUB, anchor="end")
    chart.line(40, 113, 1160, 113)
    chart.text(40, 191, "Policy", 23, INK, "bold")
    chart.text(235, 191, "Run", 23, INK, "bold", "middle")
    chart.text(616, 148, "Gap minus braking distance (m)", 24, INK, "bold", "middle")
    chart.text(1063, 148, "Clearance (m)", 24, INK, "bold", "middle")
    chart.text(1063, 191, "With limit", 23, SEA, "bold", "middle")
    chart.line(303, 160, 925, 160)
    chart.line(966, 160, 1160, 160)
    centers = (399, 617, 835)
    for x, (_, label, color) in zip(centers, columns):
        chart.text(x, 191, label, 23, color, "bold", "middle")
    chart.line(40, 207, 1160, 207)
    span = max(abs(row["timing"][key]) for _, row in cases for key, _, _ in columns)
    if not 0 < span < 10:
        raise ValueError("Check the margin axis")
    for j, (name, row) in enumerate(cases):
        y = 214 + pitch * (j + 0.5)
        if not j or name != cases[j - 1][0]:
            if j:
                chart.line(40, y - pitch / 2, 1160, y - pitch / 2)
            chart.text(40, y + 8, name, 23, INK, "bold")
        label = row["street"].removeprefix("scene-") + " " + row["seed"]
        chart.text(235, y + 8, label, 22, SUB, anchor="middle")
        for x, (key, _, color) in zip(centers, columns):
            margin = row["timing"][key]
            origin = x - 68
            fill = color if margin >= 0 else RED
            end = origin + 106 * margin / span
            if end < x - 99:
                raise ValueError("Negative value outside chart")
            chart.line(origin, y - 14, origin, y + 14, SUB, 1.4)
            chart.line(origin, y, end, y, fill, 4.5)
            chart.dot(end, y, fill, 6.5)
            chart.text(x + 104, y + 8, f"{margin:.2f}".replace("-", "−"), 22, fill, "bold", "end")
        color = SEA if row["front"] else RUST
        chart.box(996, y - 18, 134, 36, "#e6f4f0" if row["front"] else "#fbeedb", 6)
        chart.text(1063, y + 8, f"{row['clearance']:.2f}", 23, color, "bold", "middle")
    return chart


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--records", type=Path)
    args = cli.parse_args()
    series = arrival.summarize(cohort.read(args.records), arrival.read())
    draw(extract(series)).save("braking_room")
