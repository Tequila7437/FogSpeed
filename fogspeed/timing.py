"""Decompose an observed change in front and rear safety on matched approaches."""

from collections import defaultdict
import json
from statistics import fmean, median

from .approach import accepted
from .warnings import read


def decomposition(pairs):
    n = len(pairs)
    if n == 0:
        raise ValueError("No matched approaches")
    gain = loss = shared = both = gained = lost = 0
    counts = [0, 0]
    early = [[], []]
    slowing = [[], []]
    diffs = defaultdict(list)
    for a, b in pairs:
        assert all(a[k] == b[k] for k in ("street", "fog", "seed"))
        x, y = a["first"], b["first"]
        assert 0 <= x <= 200 * accepted(a) and 0 <= y <= 200 * accepted(b)
        diffs[a["street"]].append(y - x)
        if accepted(a) and accepted(b):
            shared += y - x
            both += 1
            for j, r in enumerate((a, b)):
                counts[j] += r["first"]
                v = r["v"][:41]
                if len(v) == 41:
                    early[j].append(v[40])
                    slowing[j].append(max((u - w) * 10 for u, w in zip(v, v[1:])))
        elif accepted(a):
            loss += x
            lost += 1
        elif accepted(b):
            gain += y
            gained += 1
    total = sum(b["first"] - a["first"] for a, b in pairs)
    assert shared + gain - loss == total
    den = n * 200
    average = lambda rows: [median(r) if r else None for r in rows]
    return dict(
        n=n,
        both=both,
        gained=gained,
        lost=lost,
        change=total / den,
        shared=shared / den,
        composition=(gain - loss) / den,
        joint_on_shared=[i / (200 * both) for i in counts] if both else None,
        changed_streets=[fmean(diffs[s]) / 200 for s in sorted(diffs)],
        median_v4=average(early),
        median_peak_deceleration=average(slowing),
        measured4=[len(x) for x in early],
    )


def contrast(rows, base, arm):
    def index(name):
        x = {
            (r["street"], r["fog"], r["seed"]): r for r in rows if r["arm"] == name and r["kind"] == "st"
        }
        assert len(x) == sum(r["arm"] == name and r["kind"] == "st" for r in rows)
        return x

    a, b = index(base), index(arm)
    assert a.keys() == b.keys()
    pairs = [(a[k], b[k]) for k in sorted(a)]
    return decomposition(pairs)


if __name__ == "__main__":
    rows = read()
    for a in (
        "original",
        "observer",
        "late1",
        "late2",
        "late3",
        "delay",
        "realtime",
        "low20",
        "high20",
        "high40",
    ):
        if any(r["arm"] == a for r in rows):
            print(a, json.dumps(contrast(rows, "layer", a), sort_keys=True))
