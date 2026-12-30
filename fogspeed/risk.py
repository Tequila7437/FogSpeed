"""Report counts and denominators for the four-policy risk table.

The default uses the matched tests. Use --archive for the earlier Alpamayo
analysis, which combined a different set of empty-road speed traces.
"""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from . import approach, platoons, cohort as co
from .metrics import events, sign_test
from .records import RESULTS, runs


def outcomes(left, right, key):
    def grouped(data):
        seen = set()
        by_street = defaultdict(list)
        for r in data:
            metrics = events(r)
            if key in metrics:
                assert r.pair not in seen
                seen.add(r.pair)
                by_street[r.street].append(int(metrics[key]))
        return seen, by_street

    ids, x = grouped(left)
    other, y = grouped(right)
    if not ids or ids != other:
        raise ValueError("Both arms must cover the same tests")
    assert len({len(v) for v in x.values()}) == 1
    a = np.array([[np.mean(x[s]), np.mean(y[s])] for s in sorted(x)])
    n = len(a)
    rng = np.random.default_rng(20261214)
    sample = a[rng.integers(n, size=(10000, n))].mean(axis=1)
    lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
    d = np.quantile(sample[:, 1] - sample[:, 0], [0.025, 0.975])
    w, l, p = sign_test(left, right, key)
    assert w == (a[:, 0] > a[:, 1]).sum() and l == (a[:, 0] < a[:, 1]).sum()
    counts = [sum(map(sum, g.values())) for g in (x, y)]
    assert np.allclose(np.array(counts) / len(ids), a.mean(axis=0))
    return dict(
        counts=counts,
        n=len(ids),
        streets=n,
        low=lo.tolist(),
        high=hi.tolist(),
        change=(counts[1] - counts[0]) / len(ids),
        ci95=d.tolist(),
        fewer=w,
        more=l,
        p=p,
    )


def archive():
    data = [
        r for r in runs() if r.policy == "alpamayo" and r.suite == "held" and (r.empty or r.kind == "st")
    ]
    left, right = [[r for r in data if r.arm == a] for a in platoons.ARMS]
    assert len(left) == len(right) == 170
    names = ("stop", "fast", "speed_failure", "lateral", "collision", "lateral_st")
    counts = {key: outcomes(left, right, key) for key in names}
    with (RESULTS / "approach.csv").open() as f:
        approaches = list(csv.DictReader(f))
    joint = approach.summary(approaches)["estimates"]
    for rows, arm in zip((left, right), platoons.ARMS):
        stopped = {(r.street, r.fog, r.seed): r for r in rows if r.kind == "st"}
        subset = [x for x in approaches if x["arm"] == arm]
        assert len(stopped) == len(subset) == 80
        for x in subset:
            r = stopped[x["street"], x["fog"], x["seed"]]
            assert x["outcome"] == r.outcome
            if int(x["front"]):
                assert not r.collision and not r.lateral and min(r.speed) < 0.5
            else:
                assert int(x["first"]) == int(x["all"]) == 0
    return dict(
        driving=counts,
        followers=platoons.summarize(platoons.read()),
        simultaneous={a: joint[a]["mean"][2] for a in platoons.ARMS},
        stopped_behind={a: round(joint[a]["mean"][0] * 80) for a in platoons.ARMS},
    )


def count_arm(records, model, arm):
    if model not in co.POLICIES or arm not in co.PAIRS:
        raise ValueError("Unknown policy or speed setting")
    batch = [x for x in records if x["arm"] == arm and x["policy"] == model]
    empty = [x for x in batch if x["phase"] == "cross" and x["kind"] == "nl"]
    approaches = [x for x in batch if x["phase"] == "cross" and x["kind"] == "st"]
    if len(empty) != 90 or len(approaches) != 80:
        raise ValueError("Incomplete driving outcomes")
    speed = co.totals(empty)
    stops = co.totals(approaches)
    rear = {}
    for fog in ("S20", "LF20"):
        traces = [
            r
            for r in batch
            if r["phase"] in ("conventional", "fog", "transfer", "panda")
            and r["fog"] == fog
            and r["street"] in co.EIGHT + co.PANDASET
        ]
        if len(traces) != 19 or {x["street"] for x in traces} != set(co.EIGHT + co.PANDASET):
            raise ValueError("Expected one speed trace per street")
        rear[fog] = {}
        for mode in ("hold", "leave", "brake", "full"):
            counts = [x["followers"][mode] for x in traces]
            if not all(type(n) == int and 0 <= n <= 2000 for n in counts):
                raise ValueError("Invalid follower count")
            rear[fog][mode] = [sum(counts), 2000 * len(traces)]
    return dict(
        empty={
            k: [speed[k], speed["assessed"] if k == "fast" else len(empty)]
            for k in ("stop", "fast", "failure", "lateral", "clean")
        },
        approach={k: [stops[k], len(approaches)] for k in ("collision", "front", "lateral")},
        joint=[sum(x["first_free"] for x in approaches), 200 * len(approaches)],
        follower_conflicts=rear,
    )


def table(rows=None):
    phases = ("cross", "conventional", "fog", "transfer", "panda")
    rows = [x for x in (co.read() if rows is None else rows) if x["phase"] in phases]
    co.check(rows, phases=phases)
    return {m: {a: count_arm(rows, m, a) for a in co.PAIRS} for m in co.POLICIES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    print(json.dumps(archive() if parser.parse_args().archive else table(), allow_nan=False, indent=2))
