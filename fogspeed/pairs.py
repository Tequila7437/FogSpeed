"""Separate the change in joint outcomes by the stopping result of each pair.

Each approach has the same 200 immediate followers. An approach enters the
shared group only when both configurations stop behind the car and retain
lateral control. The two contributions always use the full denominator.
"""

from collections import defaultdict
from itertools import product
import json

from . import cohort as co

FOLLOWERS = 200
CONTRASTS = (
    ("orig", "g8"),
    ("observer", "g8"),
    ("g8", "late1"),
    ("g8", "late2"),
    ("g8", "late3"),
    ("realtime", "tight"),
)


def index(rows):
    out = {}
    for row in rows:
        if row["kind"] != "st":
            raise ValueError("A pair must contain two approaches to a stopped car")
        key = (row["street"], row["fog"], row["seed"])
        if key in out:
            raise ValueError(f"Duplicate approach {key}")
        n = row["first_free"]
        ok = co.accepted(row)
        if type(n) is not int or not 0 <= n <= FOLLOWERS or (n > 0 and not ok):
            raise ValueError("Invalid number of joint successes")
        out[key] = (ok, n)
    return out


def difference(left, right):
    """Describe the change from the left configuration to the right one."""
    a = index(left)
    b = index(right)
    if not a or a.keys() != b.keys():
        raise ValueError("Supply the same approaches on both sides")
    if (
        len({r["policy"] for r in left + right}) != 1
        or len({r["arm"] for r in left}) != 1
        or len({r["arm"] for r in right}) != 1
    ):
        raise ValueError("Each side must contain one configuration of the same policy")
    common = [k for k in a if a[k][0] and b[k][0]]
    unique = [k for k in a if a[k][0] != b[k][0]]
    denom = FOLLOWERS * len(a)
    shared = FOLLOWERS * len(common)
    n = [sum(v[1] for v in arm.values()) for arm in (a, b)]
    x, y = [sum(arm[k][1] for k in common) for arm in (a, b)]
    u, v = [sum(arm[k][1] for k in unique) for arm in (a, b)]
    if (x + u, y + v) != tuple(n):
        raise ArithmeticError("Paired counts do not sum to the total")
    return dict(
        approaches=len(a),
        denominator=denom,
        joint=n,
        shared=len(common),
        shared_counts=[x, y],
        conditional=[x / shared, y / shared] if shared else [None, None],
        one_sided_counts=[u, v],
        shared_change=(y - x) / denom,
        one_sided_change=(v - u) / denom,
        change=(n[1] - n[0]) / denom,
    )


def summarize(rows, policies=co.POLICIES, contrasts=CONTRASTS):
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "st" and r["phase"] in ("cross", "report", "delay", "react"):
            groups[r["policy"], r["arm"]].append(r)
    expected = set(product(co.NUSCENES, co.STOP, "HJ"))
    out = {}
    for model in policies:
        out[model] = {}
        for a, b in contrasts:
            left, right = groups[model, a], groups[model, b]
            if set(index(left)) != expected or set(index(right)) != expected:
                raise ValueError(f"Missing approaches for {model} {a} {b}")
            out[model][a + "/" + b] = difference(left, right)
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(co.read()), allow_nan=False, indent=2))
