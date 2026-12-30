"""Recheck steering comparisons by shared road segment and recording session.

The visual-assistance test includes four driving policies. The earlier encoder
experiments used UniAD and LTF on PandaSet, with separate placement criteria.
"""

from collections import Counter, defaultdict
from itertools import product
import json
from math import comb
from . import cohort as co, matched, records, repeatability as rp, roads, steering

STREETS = co.NUSCENES + co.PANDASET


def probability(deltas):
    """Exact two-sided paired sign permutation with one sign per group."""
    counts = Counter({0: 1})
    for d in deltas:
        a = Counter()
        for value, n in counts.items():
            a[value + d] += n
            a[value - d] += n
        counts = a
    observed = abs(sum(deltas))
    return sum(n for value, n in counts.items() if abs(value) >= observed) / sum(counts.values())


def sign_test(values):
    k = sum(x > 0 for x in values)
    n = k + sum(x < 0 for x in values)
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n)


def grouped(values, units):
    """Count all pairs; flip the sum for each group without changing clip weights."""
    streets = [s for unit in units for s in unit]
    if len(streets) != len(set(streets)) or set(streets) != set(values):
        raise ValueError("Every clip must belong to exactly one group")
    out = []
    for unit in units:
        counts = [sum(values[k][j] for k in unit) for j in range(3)]
        out.append(dict(pairs=counts[0], original=counts[1], changed=counts[2]))
    return out


def steering_tests(rows):
    steering.check(rows)
    summary = {}
    for rule in ("scene", "log", "session"):
        n, p = roads.units(STREETS, rule)
        units = n + p
        result = {}
        for m in co.POLICIES:
            counts = defaultdict(lambda: [0, 0, 0])
            for r in rows:
                if r["policy"] != m or r["kind"] != "nl":
                    continue
                x = counts[r["street"]]
                x[0] += int(r["arm"] == "g8")
                x[1 + steering.ARMS.index(r["arm"])] += int(co.events(r)["lateral"])
            if any(z[0] != 2 for z in counts.values()):
                raise ValueError("Two visibilities per street are required")
            blocks = grouped(counts, units)
            deltas = [q["changed"] - q["original"] for q in blocks]
            result[m] = dict(
                p=probability(deltas),
                blocks=blocks,
                improved=sum(x < 0 for x in deltas),
                worse=sum(x > 0 for x in deltas),
            )
        adjusted = matched.holm({m: v["p"] for m, v in result.items()})
        for m in result:
            result[m]["adjusted"] = adjusted[m]
        summary[rule] = result
    return summary


def compare_archive(archive, policy, calibrated, approach=False):
    suite = "transfer_calibrated" if calibrated else "transfer_panda"
    kind = "st" if approach else "nl"
    names = ("distilled", "distilled_layer") if approach else ("layer", "distilled_layer")
    weather = ("LF20", "LF40") if calibrated else ("S10", "S20", "S40")
    all_keys = set(product(co.PANDASET, weather, names))
    cases = {}
    for r in archive:
        if (r.suite, r.policy, r.kind) != (suite, policy, kind) or r.arm not in names:
            continue
        k = (r.street, r.fog, r.arm)
        if k in cases or k not in all_keys or r.seed != ("K" if calibrated else "A"):
            raise ValueError("Unexpected archived comparison")
        cases[k] = r
    if set(cases) != all_keys:
        raise ValueError("Missing archived runs")
    counts = {s: [0, 0, 0] for s in co.PANDASET}
    for s, w in product(co.PANDASET, weather):
        a, b = [cases[s, w, t] for t in names]
        if a.path_ok != b.path_ok:
            raise ValueError("Placement screen changed between arms")
        if approach and not a.path_ok:
            continue
        q = counts[s]
        q[0] += 1
        for i, r in enumerate((a, b), 1):
            q[i] += int(r.collision if approach else r.lateral)
    sign = [b - a for _, a, b in counts.values()]
    sessions = grouped(counts, roads.SESSIONS)
    return dict(streets=counts, sessions=sessions, street_sign=sign_test(sign))


def report():
    first = steering.read()
    notes = rp.read(rp.PATH)
    second = [v["drive"] for v in notes]
    patch = {co.identity(r): r for r in second if r["arm"] in steering.ARMS}
    target = {co.identity(r) for r in first if r["policy"] == "uniad"}
    if (
        len(second) != 252
        or len(patch) != 168
        or set(patch) != target
        or any(r["policy"] != "uniad" for r in second)
    ):
        raise ValueError("Independent UniAD drives do not cover the paired conditions")
    repeat = [r if r["policy"] != "uniad" else patch[co.identity(r)] for r in first]
    archive = list(records.runs())
    if len(archive) != 4058:
        raise ValueError("Incomplete development archive")
    return dict(
        first=steering_tests(first),
        repeat=steering_tests(repeat),
        uniad=compare_archive(archive, "uniad", True),
        ltf=compare_archive(archive, "ltf", True),
        conventional=compare_archive(archive, "ltf", False),
        stopped=compare_archive(archive, "ltf", False, True),
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
