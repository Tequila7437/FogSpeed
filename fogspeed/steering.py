"""Compare the same four policies with and without a separate visual steering module.

Recalculate the statistics with python -m fogspeed.steering. To repeat the
platoon simulations for all arms, use --simulate.
"""

import argparse
import gzip
from itertools import product
import json
import numpy as np
from . import cohort as co
from . import matched
from . import roads

PATH = co.RESULTS / "steering.jsonl.gz"
ARMS = ("g8", "turn")


def entries():
    return product(co.NUSCENES + co.PANDASET, ("nl", "st"), ("LF20", "LF40"), ("R68",), ARMS)


def phase_for(street, kind):
    if street in co.PANDASET:
        return "panda" if kind == "nl" else "pcar"
    return "transfer" if kind == "nl" else "ncar"


def check(rows, models=co.POLICIES, simulate=False):
    expected = set(product(models, entries()))
    actual = {(r["policy"], co.identity(r)) for r in rows}
    if expected != actual or len(actual) != len(rows):
        raise ValueError("Missing or repeated steering trials")
    for r in rows:
        if r["phase"] != phase_for(r["street"], r["kind"]):
            raise ValueError("Inconsistent duration")
        if r["kind"] == "st":
            if not all(x in r for x in ("first_free", "first_hold", "all_free")):
                raise ValueError("Missing joint outcomes")
            if simulate and any(r[k] != v for k, v in co.joint(r).items()):
                raise ValueError("Joint traffic counts changed")
        elif r["street"] in co.EIGHT + co.PANDASET and r["fog"] == "LF20":
            if set(r["followers"]) != {"hold", "brake", "full", "leave"}:
                raise ValueError("Missing empty-street counts")
            if simulate and co.followers(r) != r["followers"]:
                raise ValueError("Empty-street traffic counts changed")
        co.events(r)
    return len(actual)


def exact(deltas):
    """Count all sign assignments for a paired two-condition failure outcome."""
    weights = np.asarray([2 * x for x in deltas])
    if not len(weights) or not np.allclose(weights, np.rint(weights)) or np.max(np.abs(weights)) > 2:
        raise ValueError("Two weather conditions are required per scene")
    probs = {0: 1}
    for w in np.rint(np.abs(weights)).astype(int):
        cur = {}
        for k, u in probs.items():
            for j in (-int(w), int(w)):
                cur[k + j] = cur.get(k + j, 0) + u
        probs = cur
    limit = abs(round(sum(weights)))
    return sum(x for d, x in probs.items() if abs(d) >= limit) / 2 ** len(weights)


def compare(rows, models=co.POLICIES, draws=10000):
    check(rows, models)
    result = {}
    for model in models:
        part = [r for r in rows if r["policy"] == model]
        by_kind = {}
        for kind, keys in (
            ("nl", ("lateral", "failure", "clean", "stop", "fast", "assessed")),
            ("st", ("lateral", "front", "near", "collision", "joint")),
        ):
            block = [r for r in part if r["kind"] == kind]
            score = {arm: co.totals([r for r in block if r["arm"] == arm]) for arm in ARMS}
            contrasts = {}
            for k in keys:
                estimate = matched.contrast(block, k, *ARMS, draws=draws)
                estimate["log"] = roads.sensitivity(estimate["by_street"], "log", draws)
                if kind == "nl" and k == "lateral":
                    estimate["permutation"] = exact(estimate["by_street"].values())
                contrasts[k] = estimate
            by_kind[kind] = dict(totals=score, contrasts=contrasts)
        followers = [r for r in part if "followers" in r]
        if len(followers) != 38:
            raise ValueError("Expected 19 empty streets and two controllers")
        by_kind["followers"] = {
            k: matched.contrast(followers, "rear_" + k, *ARMS, draws=draws)
            for k in ("hold", "leave", "brake", "full")
        }
        result[model] = by_kind
    probs = matched.holm({m: r["nl"]["contrasts"]["lateral"]["permutation"] for m, r in result.items()})
    for model in models:
        result[model]["nl"]["contrasts"]["lateral"]["adjusted_permutation"] = probs[model]
    return result


def read():
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    matches = read()
    check(matches, simulate=parser.parse_args().simulate)
    print(json.dumps(compare(matches), allow_nan=False, indent=2))
