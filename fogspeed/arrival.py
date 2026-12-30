"""Braking room at capture, at the first report and half a second later.

Run python -m fogspeed.arrival next to the published results directory.
"""

from collections import Counter
import gzip
from itertools import product
import json
from math import isclose, isfinite
from statistics import median

from . import cohort as co
from .control import braking_distance

PATH = co.RESULTS / "braking_gaps.jsonl.gz"
ARMS = ("realtime", "tight")
OFFSETS = (-7, 0, 5)


def describe(row, extra):
    """Read actual speeds at the recorded times. The terminal state counts."""
    k = row["report"]
    v = row["v"] + [row["final_speed"]]
    if extra["report"] != k:
        raise ValueError("Mismatched first report")
    if k is None:
        if extra["gaps"] or row["report_gap"] is not None:
            raise ValueError("Unreported vehicle with an assigned gap")
        return None
    if not (7 <= k < len(row["v"])) or (k - 7) % 5:
        raise ValueError("Report outside the camera sampling schedule")
    if len(extra["gaps"]) != len(OFFSETS) or extra["gaps"][1] != row["report_gap"]:
        raise ValueError("Inconsistent gap")
    margins = []
    for off, gap in zip(OFFSETS, extra["gaps"]):
        if k + off >= len(v):
            if gap is not None:
                raise ValueError("Gap recorded beyond the last state")
            margins.append(None)
        else:
            if gap is None or not isfinite(gap) or gap < 0:
                raise ValueError("Invalid bumper gap")
            margins.append(gap - braking_distance(v[k + off]))
    deceleration = (v[k] - v[k + 1]) / 0.1
    if not isfinite(deceleration):
        raise ValueError("Missing speed after the report")
    return dict(capture=margins[0], report=margins[1], later=margins[2], deceleration=deceleration)


def counts(rows):
    outcome = Counter()
    for x in rows:
        if x is None:
            outcome["no_report"] += 1
            continue
        outcome["reports"] += 1
        if x["capture"] < 0:
            outcome["negative_at_capture"] += 1
        if x["report"] < 0:
            outcome["negative_at_report"] += 1
            if x["capture"] >= 0:
                outcome["lost_during_delay"] += 1
        if x["later"] is None:
            outcome["no_later_state"] += 1
        elif x["report"] >= 0 and x["later"] < 0:
            outcome["lost_after_report"] += 1
    return dict(outcome)


def summarize(rows, geometry):
    expected = set(product(co.POLICIES, co.NUSCENES, co.STOP, "HJ", ARMS))

    def index(records):
        out = {}
        for r in records:
            key = tuple(r[z] for z in ("policy", "street", "fog", "seed", "arm"))
            if key in out:
                raise ValueError("Repeated approach")
            out[key] = r
        if set(out) != expected:
            raise ValueError("Incomplete approach list")
        return out

    data = index(r for r in rows if r["phase"] == "delay" and r["arm"] in ARMS)
    gaps = index(geometry)
    effects = {}
    for policy in co.POLICIES:
        aligned = []
        delta = []
        detail = []
        result = {}
        for arm in ARMS:
            cases = []
            group = []
            for key in sorted(k for k in expected if k[0] == policy and k[-1] == arm):
                r = data[key]
                event = co.events(r)
                info = describe(r, gaps[key])
                if info is not None and not isclose(info["report"], event["margin"], abs_tol=1e-10):
                    raise ArithmeticError("Inconsistent stopping margin")
                cases.append(info)
                group.append(r)
                if arm != ARMS[0]:
                    continue
                companion = data[key[:-1] + (ARMS[1],)]
                aligned.append(r["report"] == companion["report"])
                end = min(
                    t["report"] if t["report"] is not None else len(t["v"]) - 1 for t in (r, companion)
                )
                delta.append(max(abs(r["v"][i] - companion["v"][i]) for i in range(end + 1)))
                if event["collision"]:
                    detail.append(
                        dict(
                            street=key[1],
                            fog=key[2],
                            seed=key[3],
                            aligned=aligned[-1],
                            clearance=companion["gap"],
                            front=co.events(companion)["front"],
                            timing=info,
                        )
                    )
            totals = co.totals(group)
            result[arm] = dict(
                counts=counts(cases),
                hits=totals["collision"],
                stops=totals["front"],
                lateral=totals["lateral"],
                joint=sum(r["first_free"] for r in group),
            )
        effects[policy] = dict(
            result,
            aligned=sum(aligned),
            maximum_speed_difference=max(delta),
            median_speed_difference=median(delta),
            collisions=detail,
        )
    return effects


def read():
    with gzip.open(PATH, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


if __name__ == "__main__":
    print(json.dumps(summarize(co.read(), read()), indent=2, allow_nan=False))
