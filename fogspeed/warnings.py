"""Separate delayed visibility, visibility bias and delayed vehicle reports.

Use python -m fogspeed.warnings to summarize the released traces.
Use --simulate to rerun each eligible platoon from its equilibrium start.
"""

from collections import Counter
from itertools import product
from statistics import median
import argparse
import gzip
import json
import math

import numpy as np

from .approach import accepted, compute
from .control import braking_distance, safe_speed
from .records import RESULTS

STOP_FOG = ("S10", "S20", "LF20", "LF40")
EMPTY_FOG = STOP_FOG + ("S40",)
ORDER = (
    "original",
    "observer",
    "layer",
    "late1",
    "late2",
    "late3",
    "low20",
    "high20",
    "high40",
    "delay",
    "realtime",
    "tight",
)


def break_even(visibility):
    """Reported / actual visibility where the command reaches the speed criterion."""
    v = safe_speed(visibility)
    return (2.0 + 0.6 * v + braking_distance(v)) / (0.49 * 0.766 * visibility)


def score(r):
    v = r["v"][:-1]
    assert v and v[0] == 10.0
    lat = r["outcome"] in ("off_route", "collision_background")
    x = int(r["fog"].lstrip("SLF"))
    if r["kind"] == "nl":
        assert r["street"] != "scene-0411"
        times = np.cumsum(np.r_[0.0, np.full(len(v) - 1, 0.1)])
        w = [s for s, t in zip(v, times) if 4 <= t <= 8]
        fast = None if not w else int(math.fsum(w) / len(w) > safe_speed(x))
        return dict(needless=int(min(v) < 0.5), fast=fast, lateral=int(lat))
    hit = r["outcome"] == "collision_lead"
    stop = accepted(r) or (not hit and r["signed"] is not None and r["signed"] > 0 and r["gap"] >= 0.5)
    near = accepted(r) and r["gap"] <= min(20.0, 1.5 * 0.766 * x)
    k = r["report"]
    if k is None:
        assert r["report_gap"] is None
    else:
        assert 0 <= k < len(v)
    return dict(
        collision=int(hit),
        lateral=int(lat),
        stopped=int(stop),
        front=int(accepted(r)),
        passed=int(not hit and not stop and r["min_signed"] < 0),
        near=int(near),
        first=k,
        speed=None if k is None else v[k],
        gap=r["report_gap"],
        margin=None if k is None else r["report_gap"] - braking_distance(v[k]),
    )


def summarize(rows, kind):
    fogs = STOP_FOG if kind == "st" else EMPTY_FOG
    groups = {}
    by_arm = {}
    for r in rows:
        if r["kind"] != kind:
            continue
        arm = r["arm"]
        k = r["street"], r["fog"], r["seed"]
        cases = by_arm.setdefault(arm, {})
        assert k not in cases
        cases[k] = r
    streets = sorted({s for a in by_arm.values() for s, f, i in a})
    assert len(streets) == (10 if kind == "st" else 9)
    expected = set(product(streets, fogs, "HJ"))
    metric = "collision" if kind == "st" else "fast"
    data = {}
    for arm, cases in by_arm.items():
        assert set(cases) == expected
        matrix = {}
        for key, r in cases.items():
            m = score(r)
            if kind == "st":
                assert 0 <= r["all"] <= r["first"] <= m["front"] * 200
                m.update(joint=r["first"] / 200, close_joint=m["near"] * r["first"] / 200)
            matrix[key] = m
        data[arm] = matrix

        def aggregate(items):
            out = {"n": len(items)}
            for col in items[0]:
                v = [m[col] for m in items if m[col] is not None]
                if col in ("first", "speed", "gap", "margin"):
                    out[col] = median(v) if v else None
                    if col == "margin":
                        out["reports"] = len(v)
                        out["negative"] = sum(x < 0 for x in v)
                elif col in ("joint", "close_joint"):
                    out[col] = math.fsum(v) / len(items)
                else:
                    out[col] = sum(v)
                    if col == "fast":
                        out["assessed"] = len(v)
            return out

        summary = aggregate(list(matrix.values()))
        summary["by_fog"] = {f: aggregate([m for (s, g, i), m in matrix.items() if f == g]) for f in fogs}
        groups[arm] = summary
    if "layer" in data:
        sample = np.random.default_rng(20261214).integers(0, len(streets), (10000, len(streets)))
        for arm, m in data.items():
            if arm == "layer":
                continue
            out = groups[arm]["versus_layer"] = {}
            for c in (
                [metric, "stopped", "joint", "close_joint", "lateral"]
                if kind == "st"
                else [metric, "needless", "lateral"]
            ):
                pairs = []
                for s in streets:
                    kk = [
                        k
                        for k in m
                        if k[0] == s and m[k][c] is not None and data["layer"][k][c] is not None
                    ]
                    if not kk:
                        break
                    pairs.append(math.fsum(m[k][c] - data["layer"][k][c] for k in kk) / len(kk))
                if len(pairs) < len(streets):
                    continue
                x = np.asarray(pairs)
                a, b = int((x > 1e-12).sum()), int((x < -1e-12).sum())
                n = a + b
                p = min(1.0, 2 * sum(math.comb(n, i) for i in range(1 + min(a, b))) / 2**n)
                out[c] = dict(delta=float(x.mean()), low=None, high=None, p=p, higher=a, lower=b)
                if n:
                    lo, hi = np.percentile(x[sample].mean(1), [2.5, 97.5])
                    out[c].update(low=float(lo), high=float(hi))
    return groups


def read():
    with gzip.open(RESULTS / "warnings.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    rows = read()
    if args.simulate:
        for i, r in enumerate(rows):
            if r["kind"] == "st":
                assert compute(r)[:2] == (r["first"], r["all"])
            if (i + 1) % 80 == 0:
                print("Verified", i + 1, flush=True)
    for kind in ("st", "nl"):
        print(json.dumps(summarize(rows, kind), indent=2))
