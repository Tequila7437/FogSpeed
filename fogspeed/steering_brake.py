"""Revisit all 80 approaches to a stopped car after adding steering assistance.

Run python -m fogspeed.steering_brake for counts, paired transitions and tests.
Add --simulate to repeat the follower simulations from the recorded speeds.
"""

import argparse
import gzip
from itertools import product
import json
import math
from . import cohort as co, matched, roads, steering_speed as ss

PATH = co.RESULTS / "steering_stops.jsonl.gz"


def entries():
    return product(co.NUSCENES, ("st",), co.STOP, ("H", "J"), ("turn",))


def compare(base, extra, models=co.POLICIES, draws=10000, simulate=False):
    pool = [r for r in base if r["phase"] == "cross" and r["policy"] in models and r["kind"] == "st"]
    unique = {}
    expected = set(entries())
    for r in pool + extra:
        m = r["policy"]
        key = co.identity(r)
        if (
            m not in models
            or r["phase"] != "cross"
            or key[:-1] + ("turn",) not in expected
            or (m, key) in unique
            or r["v"][0] != 10
            or not all(math.isfinite(x) and x >= 0 for x in r["v"] + [r["final_speed"]])
        ):
            raise ValueError("Wrong road, speed, condition or duplicate run")
        if simulate and any(r[k] != x for k, x in co.joint(r).items()):
            raise ValueError("Follower replay mismatch")
        unique[m, key] = r
    if (
        len(pool) != 160 * len(models)
        or len(extra) != 80 * len(models)
        or any(r["arm"] != "turn" for r in extra)
    ):
        raise ValueError("Expected 80 cases for each arm of each policy")
    output = {}
    for m in models:

        def records(a):
            return [unique[m, k[:-1] + (a,)] for k in entries()]

        orig, layer, assisted = map(records, ("orig", "g8", "turn"))
        totals = {arm: co.totals(records(arm)) for arm in ("orig", "g8", "turn")}
        transitions = dict(
            lost_to_lateral=0,
            recovered=0,
            original_hits=0,
            kept_stops=0,
            new_hits=0,
            new_lateral=0,
            gained=0,
            lost=0,
            removed_lateral=0,
        )
        for x, y, z in zip(orig, layer, assisted):
            a, b, c = map(co.events, (x, y, z))
            if a["front"] and b["lateral"]:
                transitions["lost_to_lateral"] += 1
                transitions["recovered"] += c["front"]
            if a["collision"]:
                transitions["original_hits"] += 1
                transitions["kept_stops"] += b["front"] * c["front"]
            transitions["new_hits"] += c["collision"] * (1 - b["collision"])
            transitions["new_lateral"] += c["lateral"] * (1 - b["lateral"])
            transitions["removed_lateral"] += b["lateral"] * (1 - c["lateral"])
            transitions["gained"] += c["front"] * (1 - b["front"])
            transitions["lost"] += b["front"] * (1 - c["front"])
        contrasts = {}
        for key in ("lateral", "front", "collision", "joint", "platoon"):
            x = matched.contrast(layer + assisted, key, "g8", "turn", draws)
            x["blocks"] = roads.sensitivity(x["by_street"], "log", draws)
            if key == "lateral":
                x["permutation"] = ss.exchange(x["by_street"], 8)
            contrasts[key] = x
        output[m] = dict(totals=totals, transitions=transitions, contrasts=contrasts)
    adjusted = matched.holm({m: x["contrasts"]["lateral"]["permutation"] for m, x in output.items()})
    for m, p in adjusted.items():
        output[m]["contrasts"]["lateral"]["adjusted"] = p
    return output


def read():
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    print(
        json.dumps(
            compare(co.read(), read(), simulate=ap.parse_args().simulate), allow_nan=False, indent=2
        )
    )
