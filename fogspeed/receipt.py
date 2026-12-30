"""Compare speed when visibility arrives with the change in follower conflict.

Run python -m fogspeed.receipt from the project root. The test vehicle uses
the original policy up to the update at 1, 2 or 3 s. We read the speed before
that update and the speed at the same time under immediate information.
"""

from collections import defaultdict
from itertools import product
import json

import numpy as np
from . import cohort as co, pairs, roads


def match(rows, model, seconds):
    if seconds not in (1, 2, 3):
        raise ValueError("Expected a delay of one, two or three seconds")
    arms = ("g8", "late" + str(seconds))
    tick = 10 * seconds
    sides = [
        [
            r
            for r in rows
            if r["policy"] == model and r["arm"] == a and r["kind"] == "st" and r["phase"] == h
        ]
        for a, h in zip(arms, ("cross", "report"))
    ]
    summary = pairs.difference(*sides)
    lookup = [{(r["street"], r["fog"], r["seed"]): r for r in side} for side in sides]
    expected = set(product(co.NUSCENES, co.STOP, ("H", "J")))
    if any(set(index) != expected for index in lookup):
        raise ValueError("Expected 80 matched approaches")
    cases = []
    for key in sorted(expected):
        left, right = [a[key] for a in lookup]
        both = co.accepted(left) and co.accepted(right)
        if min(len(left["v"]), len(right["v"])) <= tick:
            continue
        x, y = [r["v"][tick] for r in (left, right)]
        if not np.isfinite([x, y]).all():
            raise ValueError("Invalid speed")
        cases.append(
            dict(
                model=model,
                street=key[0],
                fog=key[1],
                seed=key[2],
                early=x,
                delayed=y,
                speed=y - x,
                conflict=(left["first_free"] - right["first_free"]) / pairs.FOLLOWERS if both else None,
            )
        )
    return cases, summary


def interval(x):
    x = x[np.isfinite(x)]
    return None if not len(x) else np.quantile(x, [0.025, 0.975]).tolist()


def statistics(cases, weights):
    if not cases:
        return dict(n=0)
    ids = list(co.NUSCENES)
    group = np.array([ids.index(x["street"]) for x in cases])
    v = np.array([[c[k] for c in cases] for k in ("early", "delayed", "speed")], float)
    medians = np.median(v, axis=1)
    d = v[2]
    faster = d > 0
    slower = d < 0
    results = dict(
        n=len(d),
        median_early=medians[0],
        median_delayed=medians[1],
        median_difference=medians[2],
        faster=int(faster.sum()),
        slower=int(slower.sum()),
        tied=int((d == 0).sum()),
    )
    if all(x["conflict"] is not None for x in cases):
        dc = np.array([x["conflict"] for x in cases])
        results.update(conflict=dc.mean(), median_conflict=np.median(dc))
    for key, w in weights.items():
        cols = w[:, group]
        total = cols.sum(axis=1)
        cols = cols[total > 0]
        n = total[total > 0]
        order = np.argsort(d)
        summed = np.cumsum(cols[:, order], axis=1)
        lower = ((n + 1) // 2)[:, None]
        upper = (n // 2 + 1)[:, None]
        meds = (
            d[order][np.argmax(summed >= lower, axis=1)] + d[order][np.argmax(summed >= upper, axis=1)]
        ) * 0.5
        results[key] = dict(
            draws=len(n),
            difference=interval(meds),
            faster=interval(cols @ faster / n),
            slower=interval(cols @ slower / n),
        )
        if "conflict" in results:
            results[key]["conflict"] = interval(cols @ dc / n)
    return results


def slopes(data, weights):
    """Common slope after centering within policy and fog at each resample."""
    numerator = np.zeros(len(weights))
    denominator = np.zeros(len(weights))
    grouped = defaultdict(list)
    for r in data:
        if r["conflict"] is not None:
            grouped[(r["model"], r["fog"])].append(r)
    for rows in grouped.values():
        if len(rows) < 2:
            continue
        z = np.zeros((len(co.NUSCENES), 5))
        for item in rows:
            x, y = item["speed"], item["conflict"]
            z[co.NUSCENES.index(item["street"])] += [1, x, y, x * x, x * y]
        n, sx, sy, sxx, sxy = (weights @ z).T
        numerator += sxy - sx * sy / np.maximum(1, n)
        denominator += sxx - sx * sx / np.maximum(1, n)
    return np.divide(numerator, denominator, where=denominator > 1e-9, out=np.full(len(weights), np.nan))


def analyze(records, seconds, models=co.POLICIES, draws=10000):
    weights = {}
    blocks = []
    for rule in ("scene", "log"):
        weights[rule], blocks = roads.draw_sums(list(co.NUSCENES), rule, draws=draws)
    keep = np.ones((1, len(co.NUSCENES)))
    data = []
    out = {}
    for model in models:
        cases, base = match(records, model, seconds)
        selected = [q for q in cases if q["conflict"] is not None]
        data.extend(selected)
        out[model] = dict(
            available=statistics(cases, weights),
            stops=statistics(selected, weights),
            missing=base["approaches"] - len(cases),
            missing_stop=base["shared"] - len(selected),
            joint=base["joint"],
        )

    def finite(x):
        return float(x) if np.isfinite(x) else None

    omit = np.asarray([[int(s not in b) for s in co.NUSCENES] for b in blocks])
    coef = slopes(data, weights["log"])
    return dict(
        seconds=seconds,
        policies=out,
        n=len(data),
        slope=finite(slopes(data, keep)[0]),
        ci=interval(coef),
        valid=int(np.isfinite(coef).sum()),
        omit_block=[finite(x) for x in slopes(data, omit)],
        omit_policy={m: finite(slopes([q for q in data if q["model"] != m], keep)[0]) for m in models},
    )


if __name__ == "__main__":
    records = co.read()
    print(json.dumps([analyze(records, t) for t in (2, 1, 3)], indent=2, allow_nan=False))
