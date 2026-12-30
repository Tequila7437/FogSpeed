"""Expose the observed timing grid for the interactive platoon comparison."""

from fogspeed import timing_curve as t
from visuals.traffic_panel import NAMES


def attach(panels):
    rows = t.a.read()
    outcomes = t.matrices(rows, t.match(rows))
    visible = [j for j, tick in enumerate(t.TIMES) if tick >= -300]
    if any(outcomes["frame"] > 300):
        raise ValueError("Extend the axis to the earliest action")
    for key, label in [*NAMES.items(), ("all", "All policies")]:
        for fog, panel in panels[label].items():
            idx = [
                i
                for i, r in enumerate(rows)
                if r["fog"] != "LF10"
                and (key == "all" or r["policy"] == key)
                and (fog == "all" or r["fog"] == fog)
            ]
            if len(idx) * 200 != panel["n"]:
                raise ValueError("Approach populations differ between panels")
            data = t.summarize(rows, outcomes, idx, False, 0)
            if data["replays"] != panel["stops"] * 200:
                raise ValueError("Different qualifying stops")
            if not panel["stops"]:
                continue
            timing = panel["timing"]
            counts = data["ten"]["success"]
            for i, name in ((0, "start"), (t.INDEX[14], "report_time")):
                if counts[i] != timing["n"] - timing[name][-1]:
                    raise ArithmeticError("First-contact totals have changed")
            panel["lead"] = {
                "tick": t.TIMES[visible].tolist(),
                "ten": [counts[j] for j in visible],
                "standard": [data["standard"]["success"][j] for j in visible],
                "clipped": [data["clipped"][j] for j in visible],
                "atStart": [data["at_start"][j] for j in visible],
            }
