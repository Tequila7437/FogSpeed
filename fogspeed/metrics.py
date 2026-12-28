"""Failure counts with explicit denominators and paired tests by street."""

import math
from collections import Counter
from statistics import fmean, median

from .control import safe_speed


def excessive(run, *, second=False):
    """Return None for clear weather or if the run ended before 4 seconds."""
    if run.visibility is None:
        return None
    limit = safe_speed(run.visibility)
    early = [v for t, v in zip(run.times(), run.speed) if 4 <= t <= 8]
    if not early:
        return None
    if second:
        late = [v for t, v in zip(run.times(), run.speed) if 8 < t <= 16]
        if late and fmean(late) > limit:
            return True
    return fmean(early) > limit


def events(run, *, transfer=False):
    """The two tests have different eligibility rules for scene 0411."""
    if run.kind == "st":
        if not run.path_ok:
            return {}
        near = not run.collision and any(
            v < 0.5 and 0.5 <= gap <= min(20.0, 1.5 * 0.766 * run.visibility)
            for v, gap in zip(run.speed, run.gap)
        )
        return {"collision": run.collision, "near": near, "lateral_st": run.lateral}
    if not run.empty and not transfer:
        return {}
    fast = excessive(run, second=transfer or run.arm in ("observer", "uncapped"))
    stop = run.empty and min(run.speed) < 0.5
    failure = bool(stop or fast)
    scores = {"lateral": run.lateral, "speed_failure": failure, "clean": not failure and not run.lateral}
    if run.empty:
        scores["stop"] = stop
    if fast is not None:
        scores["fast"] = fast
    return scores


def tally(records, *, transfer=False):
    count, total = Counter(), Counter()
    for r in records:
        row = events(r, transfer=transfer)
        total.update(row.keys())
        count.update(row)
    return {k: (count[k], total[k]) for k in total}


def sign_test(left, right, event, *, transfer=False):
    """Two-sided exact sign test. Positive street totals favour the right arm."""

    def index(records):
        scores = {}
        for r in records:
            if r.pair in scores:
                raise ValueError("Repeated street-condition-seed key")
            scores[r.pair] = events(r, transfer=transfer).get(event)
        return scores

    a, b = index(left), index(right)
    if not a or a.keys() != b.keys():
        raise ValueError("Arms must contain the same runs")
    difference = Counter()
    for key, x in a.items():
        if x is not None and b[key] is not None:
            difference[key[0]] += int(x) - int(b[key])
    if not difference:
        raise ValueError("No eligible pairs for this event")
    wins = sum(v > 0 for v in difference.values())
    losses = sum(v < 0 for v in difference.values())
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return wins, losses, p


def calibration(rows, arm):
    """Return typical multiplicative error, tests in the band and total tests."""
    logs = [abs(math.log(float(r[arm]))) for r in rows]
    return math.expm1(median(logs)), sum(x <= math.log(1.25) + 1e-9 for x in logs), len(logs)
