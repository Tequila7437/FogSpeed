"""Locate the first distance shortfall at two decision times in fog.

The gap comes from simulation logs and is used only for scoring. Vehicle
speed is in m/s, gap is in m and each time step is 0.1 seconds.
"""

import json
from collections import Counter
from math import isfinite
from statistics import median
from . import cohort
from .control import braking_distance

RECEIPT = {"g8": 0, "late1": 10, "late2": 20, "late3": 30}


def margin(v, gap):
    if not isfinite(gap) or gap < 0:
        raise ValueError("Invalid separation")
    return gap - braking_distance(v)


def score(r):
    if r["kind"] != "st":
        raise ValueError("Missing stopped car")
    start, onset = RECEIPT[r["arm"]], r["report"]
    reached = start < len(r["v"])
    if (r["arrival_gap"] is not None) != reached:
        raise ValueError("Visibility time outside trace")
    if onset is not None and not start <= onset < len(r["v"]):
        raise ValueError("Unordered events")
    a = margin(r["v"][start], r["arrival_gap"]) if reached else None
    b = margin(r["v"][onset], r["report_gap"]) if onset is not None else None
    hit = r["outcome"] == "collision_lead"
    group = "no_hit"
    if hit:
        if a is not None and a < 0:
            group = "receipt"
        elif b is None:
            group = "no_report"
        elif b < 0:
            group = "report"
        else:
            group = "nonnegative"
    return a, b, group


def summarize(rows):
    result = {}
    for arm in RECEIPT:
        sample = [
            r for r in rows if r["kind"] == "st" and r["arm"] == arm and r["phase"] in {"cross", "report"}
        ]
        if not sample:
            continue
        if len({r["policy"] for r in sample}) != 1 or len(sample) != 80:
            raise ValueError("Supply a single complete policy")
        expected = {(s, f, tag) for s in cohort.NUSCENES for f in cohort.STOP for tag in "HJ"}
        if {(r["street"], r["fog"], r["seed"]) for r in sample} != expected:
            raise ValueError("Unpaired trials")
        scored = [score(r) for r in sample]
        counts = Counter(t for _, _, t in scored)
        hits = Counter(r["fog"] for r in sample if r["outcome"] == "collision_lead")
        if sum(hits.values()) + counts["no_hit"] != len(sample):
            raise ValueError("Collision count mismatch")
        out = dict(n=len(sample), hit=dict(hits), counts=dict(counts))
        for i, name in enumerate(("arrival", "report")):
            values = [x[i] for x in scored if x[i] is not None]
            out[name] = dict(
                available=len(values),
                negative=sum(v < 0 for v in values),
                median=median(values) if values else None,
            )
        result[arm] = out
    return result


if __name__ == "__main__":
    records = cohort.read()
    cohort.check(records)
    for m in cohort.POLICIES:
        print(m, json.dumps(summarize([r for r in records if r["policy"] == m]), indent=2))
