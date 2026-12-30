"""Replay speed advice relative to the camera frame that triggers a report.

The camera time is reconstructed after each run. Negative offsets are timing
interventions for analysis. They are never fed back to the driving policy.
"""

from functools import lru_cache
import argparse
import gzip
import json
import math
from itertools import product

import numpy as np
from . import alert, budget, capture, cohort, dense, early_estimate, roads
from .braking_traffic import decode, encode

FILE = cohort.RESULTS / "advice_offset.jsonl.gz"
STEP = 20
OFFSETS = tuple(sorted({*range(-480, 41, 5), 6, 14}))
RULES = ("ten", "standard")
META = early_estimate.FIELDS
N = 200
SEED = 2026123012


def when(report, delta):
    """Return the activation tick, with the approach starting at tick zero."""
    if type(delta) is not int or delta not in OFFSETS:
        raise ValueError("Unknown action time")
    frame = capture.trigger(report, 0)
    if frame is None or not 0 <= frame < 480:
        raise ValueError("The trajectory must have a triggering frame")
    return max(0, frame + delta)


def ticks(report):
    return sorted({when(report, t) for t in OFFSETS})


def cap(visibility, rule):
    if visibility not in (10, 20, 40) or rule not in RULES:
        raise ValueError("Unexpected fog or speed rule")
    if rule == "ten":
        return budget.limit(visibility, 10)
    return budget.simulator().C.v_safe_human(visibility)


@lru_cache(None)
def population(visibility):
    return alert.pt.population(0, visibility)


def inventory():
    """Use the same four policies and frozen braking and detection settings."""
    records, more = cohort.read(), dense.read()
    dense.check(more, "LF10")
    images = alert.ff.to_index(capture.read())
    main = alert.check([q for q in alert.read() if q["batch"] == 0], 0, cohort.POLICIES)
    if main.keys() != images.keys():
        raise ValueError("Incomplete paired observations")
    result = []
    for m in cohort.POLICIES:
        for group in ("realtime", "dense"):
            for r in early_estimate.trials(group, records, m, more):
                if group == "dense":
                    controls = dict(r["advice"])
                else:
                    key = tuple(r[k] for k in alert.ff.FIELDS)
                    a, b = main[key], images[key]
                    if a["report"] != b["report"] or a["report"] != r["report"]:
                        raise ValueError("Trigger differs from earlier replays")
                    controls = {**a, **b}
                if cohort.accepted(r) != ("start" in controls):
                    raise ValueError("Inconsistent stopping outcome")
                if cohort.accepted(r):
                    when(r["report"], 0)
                result.append((r, controls))
    if len({early_estimate.case(r)[:-1] for r, _ in result}) != len(result) or len(result) != 400:
        raise ValueError("Incomplete approaches")
    return result


def replay(r, pilot=False):
    out = {k: r[k] for k in META}
    if not cohort.accepted(r):
        return out
    v = int(r["fog"][-2:])
    fp, law, x, u = population(v)
    track = early_estimate.bias.path(r)
    steps = ticks(r["report"])
    if pilot:
        steps = sorted({when(r["report"], d) for d in (-480, -5, 0, 6, 14)})
    for rule in RULES:
        target = np.minimum(fp["v0"], cap(v, rule))
        out[rule] = {}
        for k in steps:
            hit, conflict, history = alert.integrate(track, fp, law, x, u, target, k, history=True)
            if len(history) != 2400:
                raise ValueError("Incomplete driver replay")
            out[rule][str(k)] = [encode(hit), encode(conflict), float((history[159][0] - x).mean())]
            del history
    return out


def validate(q, run, controls, pilot=False):
    keep = cohort.accepted(run)
    if any(q[k] != run[k] for k in META) or set(q) != set(META).union(RULES if keep else ()):
        raise ValueError("Unexpected case or stopping outcome")
    if not keep:
        return
    t = q["report"]
    expected = ticks(t) if not pilot else {when(t, d) for d in (-480, -5, 0, 6, 14)}
    for rule in RULES:
        if set(q[rule]) != set(map(str, expected)):
            raise ValueError("Missing action times")
        for k, (hit, conflict, distance) in q[rule].items():
            decode(hit)
            decode(conflict)
            if not 0.0 <= distance <= 80.000001:
                raise ValueError("Distance outside valid range")
            if int(k) >= 160 and abs(distance - q[rule][str(max(expected))][2]) > 1.0e-8:
                raise ValueError("Action changed travel before its onset")
    for d, name in [(-480, "start"), (0, "image"), (6, "image_plus_3"), (14, "report_time")]:
        item = q["ten"][str(when(t, d))]
        ref = controls[name]
        if item[0] != ref["any_contact"] or item[1] != ref["immediate"]:
            raise ValueError(f"Unmatched reference outcome for {name}")


def read():
    with gzip.open(FILE, "rt") as src:
        return [json.loads(a) for a in src]
