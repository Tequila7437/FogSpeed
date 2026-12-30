"""Compare all policies on the same complete sets of driving conditions.

Run python -m fogspeed.matched for the street-level estimates. The outcomes are
fractions of trials or simulated followers. Intervals use paired street draws.
"""

from collections import defaultdict
import json
from math import isfinite
from . import cohort as co

POLICIES = co.POLICIES


def holm(p_values):
    """Adjust a named family of two-sided probabilities in ascending order."""
    if not p_values or not all(isfinite(p) and 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("Missing or invalid probability")
    out = {}
    peak = 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda k: k[1])):
        peak = max(peak, min(1.0, (len(p_values) - rank) * p))
        out[name] = peak
    return out


def contrast(rows, metric, left="orig", right="g8", draws=10000):
    """Match the scene, fog and replicate, then draw streets within datasets."""
    if not rows or len({r["policy"] for r in rows}) != 1 or len({r["kind"] for r in rows}) != 1:
        raise ValueError("Supply one policy and one road setting")
    a = [r for r in rows if r["arm"] == left]
    b = [r for r in rows if r["arm"] == right]
    v = co.paired(a, b, metric, draws=draws)
    changes = v.pop("by_street")
    names = [s for s in co.NUSCENES + co.PANDASET if s in {r["street"] for r in a}]
    v.update(by_street=dict(zip(names, changes)), left=left, right=right, attempts=len(a))
    return v


def adjust(block):
    """Adjust one fully enumerated family, keeping individual probabilities."""
    p = holm({key: result["p"] for key, result in block.items()})
    return {k: dict(x, adjusted_p=p[k]) for k, x in block.items()}


def compare(records, draws=10000):
    """Run only comparisons for which the full four-policy cohort is present."""
    counts = co.check(records)
    groups = defaultdict(list)
    for r in records:
        groups[r["policy"], r["phase"], r["kind"]].append(r)
    results = {"attempts_per_policy": counts, "policies": list(POLICIES)}
    if "cross" in counts:
        for kind, metric in (("nl", "failure"), ("st", "collision"), ("st", "joint")):
            estimates = {m: contrast(groups[m, "cross", kind], metric, draws=draws) for m in POLICIES}
            results[metric] = adjust(estimates)
    if {"fog", "conventional", "transfer", "panda"}.issubset(counts):
        results["followers"] = {}
        for variant in ("hold", "leave", "brake", "full"):
            table = {}
            for m in POLICIES:
                for fog, phases in (("S20", ("conventional", "fog")), ("LF20", ("transfer", "panda"))):
                    block = [
                        r
                        for phase in phases
                        for r in groups[m, phase, "nl"]
                        if r["fog"] == fog and r["street"] in co.EIGHT + co.PANDASET
                    ]
                    if len(block) != 38 or len({r["street"] for r in block}) != 19:
                        raise ValueError("Incomplete follower comparison")
                    for r in block:
                        if not 0 <= r["followers"][variant] <= 2000:
                            raise ValueError("Invalid conflict count")
                    table[m + "/" + fog] = contrast(block, "rear_" + variant, draws=draws)
            results["followers"][variant] = adjust(table) if variant == "hold" else table
    if "cross" in counts:
        timing = {}
        for phase in ("report", "bias", "delay", "react", "parts"):
            if phase not in counts:
                continue
            for arm in co.COMMON[phase]:
                for m in POLICIES:
                    both = groups[m, "cross", "st"] + groups[m, phase, "st"]
                    timing[m + "/" + arm] = {
                        k: contrast(both, k, "g8", arm, draws) for k in ("collision", "front", "joint")
                    }
        if timing:
            results["sensitivity"] = timing
    return results


if __name__ == "__main__":
    print(json.dumps(compare(co.read()), allow_nan=False, indent=2))
