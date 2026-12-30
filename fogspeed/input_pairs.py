"""Compare the same policy, street, fog and seed with measured and fixed motion."""

from collections import defaultdict
import json

import numpy as np

from . import cohort as co, roads


def indicators(a, b):
    """Count all stops. Compare excessive speed when both records reach 4 s."""
    common = a["assessed"] and b["assessed"]
    stopped = common and a["stop"] and not a["fast"]
    return [
        1,
        a["stop"],
        b["stop"],
        common,
        common and a["fast"],
        common and b["fast"],
        stopped,
        stopped and b["fast"] and not b["stop"],
    ]


def summarize(rows):
    data = [row for row in rows if row["phase"] == "fix"]
    co.check(data, phases=["fix"])
    pairs = defaultdict(dict)
    for r in data:
        key = (r["policy"], r["street"], r["fog"], r["seed"])
        pairs[key][r["arm"]] = co.events(r)
    counts = np.zeros((len(co.POLICIES), len(co.NINE), 8), dtype=int)
    for (model, street, _, _), runs in pairs.items():
        counts[co.POLICIES.index(model), co.NINE.index(street)] += indicators(runs["orig"], runs["fixed"])
    fields = (
        "starts",
        "measured_stops",
        "fixed_stops",
        "both_assessed",
        "measured_fast",
        "fixed_fast",
        "stop_only",
        "stop_to_fast",
    )
    totals = counts.sum(axis=0)
    out = {m: dict(zip(fields, c.sum(axis=0).tolist())) for m, c in zip(co.POLICIES, counts)}
    out["all"] = dict(zip(fields, totals.sum(axis=0).tolist()))
    weights, blocks = roads.draw_sums(co.NINE, "log", draws=10000)
    draws = weights @ totals
    if np.any(draws[:, 6] == 0):
        raise ValueError("No eligible stops in at least one resample")
    out["groups"] = len(blocks)
    out["speed_change_ci"] = np.quantile(
        (draws[:, 5] - draws[:, 4]) / draws[:, 3], [0.025, 0.975]
    ).tolist()
    out["stop_to_fast_ci"] = np.quantile(draws[:, 7] / draws[:, 6], [0.025, 0.975]).tolist()
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(co.read()), indent=2))
