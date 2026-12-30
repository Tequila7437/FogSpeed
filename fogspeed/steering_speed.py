"""Compare speed control with both steering methods at 20 m visibility.

Run python -m fogspeed.steering_speed. The two arms that use the safety layer
come from the calibrated-fog steering comparison. Use --simulate to rerun the
follower calculations.
"""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
import math
from . import cohort as co, matched, roads, steering

PATH = co.RESULTS / "steering_speed.jsonl.gz"
PAIRS = {"native": ("orig", "g8"), "shared": ("path", "turn")}
PRIMARY = ("rear_hold", "joint")


def entries(arms=("orig", "path")):
    return product(co.NUSCENES + co.PANDASET, ("nl", "st"), ("LF20",), ("R68",), arms)


def combine(layer, extra, models=co.POLICIES, simulate=False):
    kept = [r for r in layer if r["policy"] in models and r["fog"] == "LF20"]
    full = []
    for rows, arms in [(extra, ("orig", "path")), (kept, ("g8", "turn"))]:
        expected = set(product(models, entries(arms)))
        if len(rows) != len(expected) or {(r["policy"], co.identity(r)) for r in rows} != expected:
            raise ValueError("Incomplete or repeated 20 m comparisons")
        for r in rows:
            if r["phase"] != steering.phase_for(r["street"], r["kind"]):
                raise ValueError("Wrong phase for the driving horizon")
            v = r["v"] + [r["final_speed"]]
            if len(v) < 2 or v[0] != 10 or not all(math.isfinite(x) and x >= 0 for x in v):
                raise ValueError("Invalid initial speed or speed record")
            if r["kind"] == "st":
                if r["arm"] in ("orig", "path") and (
                    r["report"] is not None or r["report_gap"] is not None
                ):
                    raise ValueError("Observer active without the layer")
                for k in ("first_free", "all_free", "first_hold"):
                    if k not in r or type(r[k]) != int or r[k] not in range(201):
                        raise ValueError("Invalid platoon count")
                if simulate and any(r[k] != x for k, x in co.joint(r).items()):
                    raise ValueError("Inconsistent approach replay")
            elif r["street"] in co.EIGHT + co.PANDASET:
                obs = r.get("followers", {})
                if set(obs) != {"hold", "brake", "full", "leave"} or any(
                    type(x) != int or x not in range(2001) for x in obs.values()
                ):
                    raise ValueError("Missing follower outcomes")
                if simulate and obs != co.followers(r):
                    raise ValueError("Inconsistent empty-road replay")
            elif "followers" in r:
                raise ValueError("Unexpected road in the empty-road analysis")
            co.events(r)
            full.append(r)
    return full


def exchange(effects, denominator):
    """Sum paired differences within road and recording blocks before flipping signs."""
    groups = sum(roads.units(list(effects), "log"), [])
    weights = []
    for block in groups:
        v = denominator * math.fsum(effects[k] for k in block)
        if abs(round(v) - v) > 1e-8:
            raise ValueError("Discrepancy in the number of driver or platoon outcomes")
        weights.append(round(v))
    hist = Counter({0: 1})
    for w in weights:
        next_hist = Counter()
        for total, n in hist.items():
            next_hist[total - w] += n
            next_hist[total + w] += n
        hist = next_hist
    limit = abs(sum(weights))
    if sum(hist.values()) != 2 ** len(groups):
        raise RuntimeError("Wrong number of paired sign patterns")
    return sum(n for total, n in hist.items() if abs(total) >= limit) / 2 ** len(groups)


def compare(layer, extra, models=co.POLICIES, draws=10000):
    rows = combine(layer, extra, models)
    out = {}
    family = {}
    for m in models:
        part = [r for r in rows if r["policy"] == m]
        measures = {
            "nl": ("failure", "clean", "assessed", "lateral"),
            "st": ("front", "collision", "joint", "lateral", "near"),
            "traffic": ("rear_hold", "rear_leave", "rear_brake", "rear_full", "early_lateral"),
        }
        out[m] = {}
        for group, metrics in measures.items():
            sample = [r for r in part if ("followers" in r if group == "traffic" else r["kind"] == group)]
            totals = {
                arm: co.totals([r for r in sample if r["arm"] == arm])
                for arm in ("orig", "path", "g8", "turn")
            }
            contrasts = {}
            for k in metrics:
                z = {}
                for mode, (a, b) in PAIRS.items():
                    estimate = matched.contrast(sample, k, a, b, draws=draws)
                    effect = estimate["by_street"]
                    estimate["blocks"] = roads.sensitivity(effect, "log", draws)
                    if k in PRIMARY and mode == "shared":
                        estimate["permutation"] = exchange(effect, 200 if k == "joint" else 2000)
                        family[m, k] = estimate
                    z[mode] = estimate
                diff = {s: v - z["native"]["by_street"][s] for s, v in z["shared"]["by_street"].items()}
                z["interaction"] = roads.sensitivity(diff, "log", draws)
                contrasts[k] = z
            out[m][group] = dict(totals=totals, contrasts=contrasts)
    adjusted = matched.holm({k: v["permutation"] for k, v in family.items()})
    for key, val in adjusted.items():
        family[key]["holm"] = val
    return out


def read():
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    data = steering.read()
    additional = read()
    combine(data, additional, simulate=parser.parse_args().simulate)
    print(json.dumps(compare(data, additional), allow_nan=False, indent=2))
