"""Plot speed and steering on the same 33 conventional-fog tests per policy."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "visuals")]
from fogspeed import cohort as co, repair
from plots import Chart, BLUE, SEA, INK, RULE

NAMES = {
    "alpamayo": "Alpamayo 1.5",
    "uniad": "UniAD",
    "ltf": "LTF",
    "drivor": "DrivoR",
}
COLUMNS = (("failure", "Speed failure"), ("lateral", "Lateral failure"), ("clean", "Neither failure"))


def counts(records, steering=None):
    selected = [r for r in records if r["phase"] == "fog"]
    if co.check(selected, phases=["fog"]) != {"fog": 66}:
        raise ValueError("All four policies must use the same street and visibility pairs")
    if steering is not None:
        selected = repair.check(selected, steering)
    out = {}
    for policy in NAMES:
        for arm in repair.ARMS if steering is not None else co.PAIRS:
            rows = [r for r in selected if r["policy"] == policy and r["arm"] == arm]
            totals = co.totals(rows)
            n = totals["n"]
            assert n == 33
            assert totals["clean"] <= totals["assessed"]
            assert totals["clean"] <= n - max(totals["failure"], totals["lateral"])
            out[policy, arm] = [totals[code] for code, _ in COLUMNS]
    return out


def render(data):
    desc = "Each bar counts runs out of 33. Speed and lateral failures can coincide. The third column requires at least four seconds of driving."
    arms = [("orig", "Original policy", BLUE), ("g8", "Safety layer", SEA)]
    if any(a == "turn" for _, a in data):
        arms.append(("turn", "Safety layer with steering assistance", "#76509a"))
    if set(data) != {(m, a) for m in NAMES for a, _, _ in arms}:
        raise ValueError("Missing policy or steering configuration")
    pitch = 26 * len(arms) + 18
    s = Chart(228 + 4 * pitch, "Speed and steering on 11 PandaSet streets", desc)
    s.text(40, 94, "Conventional fog at 10, 20 and 40 m visibility. Each bar counts runs out of 33.", 23)
    for x, (_, label, color) in zip((40, 358, 654), arms):
        s.box(x, 125, 32, 14, color, 3)
        s.text(x + 44, 140, label, 23, color, "bold")
    x_axes = (244, 562, 880)
    s.line(39, 162, 1160, 162)
    s.text(40, 199, "Policy", 24, INK, "bold")
    for x, (_, title) in zip(x_axes, COLUMNS):
        s.text(x, 199, title, 24, INK, "bold")
    for i, (model, name) in enumerate(NAMES.items()):
        y = 212 + (i + 0.5) * pitch
        if i % 2 == 0:
            s.box(22, y - pitch / 2 + 1, 1155, pitch - 2, "#f3f7f9", 9)
        s.text(40, y + 7, name, 23, INK, "bold")
        for j, (arm, _, color) in enumerate(arms):
            offset = (j - (len(arms) - 1) / 2) * 26
            for x, val in zip(x_axes, data[model, arm]):
                s.box(x, y + offset - 7, 220, 14, RULE, 3)
                if val:
                    s.box(x, y + offset - 7, 220 * val / 33, 14, color, 2)
                s.text(x + 269, y + offset + 7, val, 22, color, "bold", "end")
    s.save("transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path)
    parser.add_argument(
        "--steering", action="store_true", help="Include the recorded test of steering assistance"
    )
    args = parser.parse_args()
    render(counts(co.read(args.records), repair.read() if args.steering else None))
