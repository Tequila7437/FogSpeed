"""Revisit the original empty-road pairs with a separate visual steering path.

Run python -m fogspeed.repair. The replays share the original street, fog,
initial state and policy seed. Use --simulate to verify the platoon results.
"""

from itertools import product
import argparse
import gzip
import json
from math import fsum
from . import cohort as co, matched, roads
from .budget import permutation

PATH = co.RESULTS / "steering_uniform.jsonl.gz"
ARMS = ("orig", "g8", "turn")


def entries():
    return product(co.PANDASET, ("nl",), ("S10", "S20", "S40"), ("A",), ("turn",))


def distance(row):
    """The simulator advances the position using the updated speed at each tick."""
    return 0.1 * fsum([*row["v"][1:], row["final_speed"]])


def check(base, extra, models=co.POLICIES, simulate=False):
    baseline = [r for r in base if r["policy"] in models and r["phase"] == "fog"]
    co.check(baseline, models, ["fog"])
    target = set(product(models, entries()))
    actual = {(r["policy"], co.identity(r)) for r in extra}
    if target != actual or len(target) != len(extra):
        raise ValueError("Missing or repeated steering drives")
    for r in extra:
        if r["phase"] != "fog" or not r["v"] or r["v"][0] != 10 or min(r["v"] + [r["final_speed"]]) < 0:
            raise ValueError("Unexpected driving condition")
        if r["fog"] == "S20":
            if set(r["followers"]) != {"hold", "brake", "full", "leave"}:
                raise ValueError("Missing platoon counts")
            if simulate and co.followers(r) != r["followers"]:
                raise ValueError("Platoon counts changed")
    return baseline + extra


def lateral_pairs(rows):
    """Separate exits within and beyond the other vehicle's total travel."""
    pairs = {}
    for row in rows:
        if row["kind"] != "nl" or row["phase"] not in ("cross", "psim"):
            continue
        if row["policy"] not in co.POLICIES:
            raise ValueError("Unknown policy")
        group = (row["phase"], row["policy"])
        key = co.identity(row)[:-1]
        runs = pairs.setdefault(group, {}).setdefault(key, {})
        arm = row["arm"]
        if arm in runs or arm not in ("orig", "g8"):
            raise ValueError("Repeated or unknown speed control")
        runs[arm] = row
    report = {}
    for phase in ("cross", "psim"):
        report[phase] = {}
        expected = {x[:-1] for x in co.manifest(phase) if x[1] == "nl"}
        for model in co.POLICIES:
            cases = pairs.get((phase, model), {})
            if set(cases) != expected or any(len(row) != 2 for row in cases.values()):
                raise ValueError("Incomplete street, visibility or seed pairs")
            report[phase][model] = pair_counts(cases.values())
    return report


def pair_counts(cases):
    """Bound speed failures when the full four-to-eight second window is missing."""
    out = dict(
        pairs=0,
        new=0,
        removed=0,
        farther=0,
        after_stop=0,
        farther_after_stop=0,
        passes_lost=0,
        passes_gained=0,
        lost_lateral=0,
        both_on_road=0,
        failure_before=0,
        failure_after=0,
        lower_original=0,
        upper_layer=0,
    )
    for pair in cases:
        orig, layer = pair["orig"], pair["g8"]
        a, b = co.events(orig), co.events(layer)
        out["pairs"] += 1
        if b["lateral"] and not a["lateral"]:
            farther = distance(layer) > distance(orig) + 1e-9
            out["new"] += 1
            out["farther"] += int(farther)
            out["after_stop"] += a["stop"]
            out["farther_after_stop"] += int(farther and a["stop"])
        out["removed"] += int(a["lateral"] and not b["lateral"])
        out["passes_lost"] += int(a["clean"] and not b["clean"])
        out["passes_gained"] += int(b["clean"] and not a["clean"])
        out["lost_lateral"] += int(a["clean"] and b["lateral"])
        if not (a["lateral"] or b["lateral"]):
            out["both_on_road"] += 1
            out["failure_before"] += a["failure"]
            out["failure_after"] += b["failure"]
        out["lower_original"] += int(a["stop"] or (len(orig["v"]) >= 81 and a["fast"]))
        out["upper_layer"] += int(b["failure"] or len(layer["v"]) < 81)
    return out


def changes(block):
    """Count cases with equal exposure as well as cases in which the drive ends sooner."""
    by_key = {}
    for r in block:
        by_key.setdefault(co.identity(r)[:-1], {})[r["arm"]] = r
    if len(by_key) != 33 or any(set(g) != set(ARMS) for g in by_key.values()):
        raise ValueError("A three-way comparison requires all 33 matched conditions")
    result = dict(
        original_to_layer=0,
        layer_to_turn=0,
        remaining=0,
        recovered=0,
        reached=0,
        clean_recovery=0,
        shorter=0,
        new=0,
        new_from_longer_drive=0,
    )
    for rows in by_key.values():
        x, a, b = [rows[k] for k in ARMS]
        original, native, separate = [co.events(t)["lateral"] for t in (x, a, b)]
        if native and not original:
            result["original_to_layer"] += 1
            if separate:
                result["remaining"] += 1
            else:
                result["recovered"] += 1
                if distance(b) >= distance(a) - 1.0e-9:
                    result["reached"] += 1
                    result["clean_recovery"] += co.events(b)["clean"]
                else:
                    result["shorter"] += 1
        if native and not separate:
            result["layer_to_turn"] += 1
        if not native and separate:
            result["new"] += 1
            if distance(b) > distance(a) + 1.0e-9:
                result["new_from_longer_drive"] += 1
    return result


def compare(base, extra, models=co.POLICIES, draws=10000, simulate=False):
    rows = check(base, extra, models, simulate=simulate)
    report = {}
    for m in models:
        group = [r for r in rows if r["policy"] == m]
        outcomes = {k: co.totals([r for r in group if r["arm"] == k]) for k in ARMS}
        contrast = {
            k: matched.contrast(group, k, "g8", "turn", draws)
            for k in ("lateral", "failure", "clean", "stop", "fast", "assessed")
        }
        lateral = contrast["lateral"]
        d = lateral["by_street"]
        lateral["session"] = roads.sensitivity(d, "session", draws)
        lateral["permutation"] = permutation(d, "scene")
        follow = [r for r in group if r["fog"] == "S20"]
        rear = {
            k: matched.contrast(follow, "rear_" + k, "g8", "turn", draws)
            for k in ("hold", "leave", "brake", "full")
        }
        progress = {k: [distance(r) for r in group if r["arm"] == k] for k in ARMS}
        report[m] = dict(
            totals=outcomes,
            contrasts=contrast,
            changes=changes(group),
            followers=rear,
            distance={k: fsum(v) / len(v) for k, v in progress.items()},
        )
    family = matched.holm({m: report[m]["contrasts"]["lateral"]["permutation"] for m in models})
    for m, p in family.items():
        report[m]["contrasts"]["lateral"]["adjusted"] = p
    return report


def read():
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument(
        "--paired", action="store_true", help="Compare original steering at matched starting conditions"
    )
    args = ap.parse_args()
    rows = co.read()
    result = lateral_pairs(rows) if args.paired else compare(rows, read(), simulate=args.simulate)
    print(json.dumps(result, allow_nan=False, indent=2))
