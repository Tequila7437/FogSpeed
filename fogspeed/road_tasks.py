"""Test the same policy on an empty street and on the approach to a stopped car.

Run python -m fogspeed.road_tasks from the repository root. The drives within
one road and fog setting can have different noise realizations. All pairings
contribute to the mean. Street groups determine the confidence intervals.
"""

from itertools import product, permutations
from statistics import fmean
from collections import defaultdict
import json
import math
from . import cohort as co, roads, matched, steering, steering_speed as ss

GROUPS = {
    "nuScenes": (co.NINE, co.STOP, ("H", "J")),
    "PandaSet": (co.PANDASET, co.FOG, None),
    "steering": (co.NINE + co.PANDASET, ("LF20",), ("R68",)),
}
PHASES = {
    "nuScenes": ("cross",),
    "PandaSet": ("fog", "panda", "pcar"),
    "steering": ("transfer", "panda", "ncar", "pcar"),
}
SCORES = ("front", "joint", "joint_near")


def seeds(group, fog):
    return GROUPS[group][2] or (("K",) if fog.startswith("L") else ("A",))


def group_rows(rows, group, model, arms, phases=None):
    if phases is None:
        phases = PHASES[group]
    streets, fogs, _ = GROUPS[group]
    data = {}
    for r in rows:
        if (
            r["policy"] != model
            or r["phase"] not in phases
            or r["arm"] not in arms
            or r["fog"] not in fogs
            or r["street"] not in streets
        ):
            continue
        key = co.identity(r)
        if key in data:
            raise ValueError("Duplicate test")
        data[key] = co.events(r)
    expected = {
        (s, k, f, j, a)
        for s, k, f, a in product(streets, ("nl", "st"), fogs, arms)
        for j in seeds(group, f)
    }
    if data.keys() != expected:
        raise ValueError("Incomplete road or weather group")
    return data


def within(empty, obstacle):
    """Each row holds the results of a configuration across repeated runs."""
    sizes = {len(row) for row in [*empty, *obstacle]}
    if len(empty) != 2 or len(obstacle) != 2 or sizes not in ({1}, {2}):
        raise ValueError("Expected two configurations and one or two repeats")
    n = sizes.pop()
    if not all(v in (0, 1) for row in empty for v in row) or not all(
        0 <= v <= 1 for row in obstacle for v in row
    ):
        raise ValueError("Invalid task fraction")
    left, right = [fmean(a) * fmean(b) for a, b in zip(empty, obstacle)]
    changes = []
    for perm in permutations(range(n)):
        raw = [fmean(e[j] * o[perm[j]] for j in range(n)) for e, o in zip(empty, obstacle)]
        changes.append(raw[1] - raw[0])
    if not math.isclose(right - left, fmean(changes), abs_tol=1.0e-12):
        raise ValueError("Incorrect pairing")
    return left, right, min(changes), max(changes)


def comparison(records, model, group, arms, draws, phases=None):
    pool = group_rows(records, group, model, arms, phases)
    streets, fogs, _ = GROUPS[group]
    by_score = {k: defaultdict(list) for k in SCORES}
    for s, f in product(streets, fogs):

        def select(kind, key):
            return [[pool[s, kind, f, j, a][key] for j in seeds(group, f)] for a in arms]

        for key in SCORES:
            by_score[key][s].append(within(select("nl", "clean"), select("st", key)))
    out = {}
    for key, entries in by_score.items():
        by_street = {s: fmean(x[1] - x[0] for x in v) for s, v in entries.items()}
        z = roads.sensitivity(by_street, "log", draws)
        left, right, low, high = [fmean(x[j] for v in entries.values() for x in v) for j in range(4)]
        if not math.isclose(right - left, z["change"], abs_tol=1.0e-12):
            raise ValueError("Unbalanced contrasts")
        out[key] = dict(z, left=left, right=right, min_change=low, max_change=high, by_street=by_street)
    return out


def compare(records, group, draws=10000):
    modes = ss.PAIRS if group == "steering" else {"native": co.PAIRS}
    data = {
        m + "/" + label: comparison(records, m, group, arms, draws)
        for label, arms in modes.items()
        for m in co.POLICIES
    }
    for score in SCORES:
        p = matched.holm({k: z[score]["p"] for k, z in data.items()})
        for key, z in data.items():
            z[score]["holm"] = p[key]
    return data


def transitions(records, group):
    """Trace each original collision and each qualifying stop to the paired run."""
    if group not in ("nuScenes", "PandaSet"):
        raise ValueError("Use the original steering")
    stage = "cross" if group == "nuScenes" else "pcar"
    counts = {}
    for m in co.POLICIES:
        subset = [r for r in records if r["phase"] == stage and r["policy"] == m]
        co.check(subset, [m], [stage])
        rows = {co.identity(r): r for r in subset if r["kind"] == "st"}
        totals = defaultdict(int)
        for key, a in rows.items():
            if a["arm"] != "orig":
                continue
            b = rows[key[:-1] + ("g8",)]
            x, y = co.events(a), co.events(b)
            totals["n"] += 1
            for name in ("front", "collision", "near", "lateral"):
                totals[name + "_original"] += x[name]
                totals[name + "_layer"] += y[name]
            if x["collision"]:
                totals["hit_to_front"] += y["front"]
                totals["hit_to_near"] += y["near"]
                totals["hit_to_lateral"] += y["lateral"]
                totals["hit_to_joint"] += b["first_free"]
            if x["front"]:
                totals["lost"] += 1 - y["front"]
                totals["front_to_lateral"] += y["lateral"]
            elif y["front"]:
                totals["gained"] += 1
        if totals["front_layer"] - totals["front_original"] != totals["gained"] - totals["lost"]:
            raise ValueError("Stop counts do not match")
        for name in ("hit_to_front", "hit_to_near", "hit_to_lateral", "hit_to_joint", "front_to_lateral"):
            totals.setdefault(name, 0)
        counts[m] = dict(totals)
    return counts


if __name__ == "__main__":
    data = co.read()
    turns = ss.combine(steering.read(), ss.read())
    for group in GROUPS:
        z = compare(turns if group == "steering" else data, group)
        print(group, json.dumps(z, indent=2, allow_nan=False))
        if group != "steering":
            print(json.dumps(transitions(data, group), indent=2))
