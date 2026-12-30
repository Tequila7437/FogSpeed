"""Compare braking after detection with anticipatory speed control.

Run python -m fogspeed.observer_tasks from the repository root.
"""

import json
from itertools import product
from statistics import fmean
from . import cohort as co, matched, road_tasks as t

ARMS = ("observer", "uncapped", "g8")
PHASES = ("cross", "react")


def reaction(row):
    """Read the first report and the change in speed over the following half second."""
    t0 = row["report"]
    if t0 is None:
        return None, None
    v = row["v"] + [row["final_speed"]]
    margin = row["report_gap"] - v[t0] ** 2 / 6.0
    dv = v[t0 + 5] - v[t0] if t0 + 5 < len(v) else None
    return margin, dv


def collisions(rows, model, arm):
    """Keep all 80 approaches and follow each collision to its paired drive."""
    if arm not in ARMS[:-1]:
        raise ValueError(arm)
    subset = [
        r
        for r in rows
        if r["policy"] == model and r["kind"] == "st" and r["phase"] in PHASES and r["arm"] in (arm, "g8")
    ]
    data = {co.identity(r): r for r in subset}
    keys = list(product(co.NUSCENES, ("st",), co.STOP, ("H", "J")))
    if len(data) != len(subset) or set(data) != {k + (a,) for k in keys for a in (arm, "g8")}:
        raise ValueError("Missing or duplicate approaches")
    margin, change, seen, targets, adequate = [], [], 0, [], []
    for k in keys:
        trial = data[k + (arm,)]
        if not co.stop_events(trial)["collision"]:
            continue
        p, dv = reaction(trial)
        event = co.stop_events(data[k + ("g8",)])
        targets.append([event[x] for x in ("front", "lateral", "collision")])
        if p is not None:
            seen += 1
            margin.append(p)
        if dv is not None:
            change.append(dv)
            if p >= 0.0:
                adequate.append(dv)
    return dict(
        hits=len(targets),
        reported=seen,
        enough=sum(x >= 0 for x in margin),
        min_margin=min(margin, default=None),
        max_margin=max(margin, default=None),
        observed_half=len(change),
        slower=sum(x < 0.0 for x in change),
        mean_change=fmean(change) if change else None,
        adequate_half=len(adequate),
        adequate_slower=sum(x < 0 for x in adequate),
        adequate_mean_acc=fmean(adequate) / 0.5 if adequate else None,
        paired=[sum(z[j] for z in targets) for j in range(3)],
    )


def analyze(rows, draws=10000):
    """Cross both repeats of the two tasks within each road and weather condition."""
    out = {}
    for m in co.POLICIES:
        pool = t.group_rows(rows, "nuScenes", m, ARMS, PHASES)
        summaries = {}
        for a in ARMS:

            def part(kind, value):
                items = [r[value] for (_, k, _, _, b), r in pool.items() if b == a and k == kind]
                if len(items) != 72:
                    raise ValueError("Expected 72 drives for each task")
                return fmean(items)

            summaries[a] = dict(
                clear=part("nl", "clean"), stop=part("st", "front"), approach=part("st", "joint")
            )
        for a in ARMS[:-1]:
            b = t.comparison(rows, m, "nuScenes", (a, "g8"), draws, phases=PHASES)
            out[m + "/" + a] = dict(
                scores=b, rates=[summaries[a], summaries["g8"]], contacts=collisions(rows, m, a)
            )
    for score in t.SCORES:
        p = matched.holm({k: z["scores"][score]["p"] for k, z in out.items()})
        for k, z in out.items():
            z["scores"][score]["holm"] = p[k]
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(co.read()), allow_nan=False, indent=2))
