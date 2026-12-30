"""Check advice timing when followers start at the test vehicle's speed or a common gap.

Use python3 -m fogspeed.start_conditions for matched outcomes. Add --simulate
to regenerate initial states and replay the 120 s approaches. All settings
use the same desired speeds, visual ranges, headways and response times.
"""

import argparse
from functools import lru_cache
import gzip
from itertools import product
import json

import numpy as np

from . import alert as a, alert_times, roads
from .braking_traffic import encode, decode

FILE = a.co.RESULTS / "start_conditions.jsonl.gz"
KEYS = (*a.ff.FIELDS, "report")
STATES = ("reference", "speed", "spacing", "both")
METHODS = ("report_time", "start")
SEED = 2026122924


def initial(x, u, length, state):
    """Replace speeds, gaps or both at the start of a replay."""
    if state not in STATES or x.shape != u.shape or length != 5.0:
        raise ValueError("Unexpected configuration")
    y = x.copy()
    if state in ("spacing", "both"):
        y[:] = -(length + 18.0) * np.arange(1, y.shape[1] + 1)
    v = np.full_like(u, 10.0) if state in ("speed", "both") else u.copy()
    gap = np.column_stack((np.zeros(len(y)), y[:, :-1])) - y - length
    if np.any(gap <= 0) or np.any(v < 0):
        raise ValueError("Invalid gap or speed")
    return y, v


@lru_cache(None)
def setup(vis, state):
    p, law, x, u = a.pt.population(0, vis)
    y, v = initial(x, u, law["L"], state)
    cap = a.pt.ba.parameters(p, vis, "ten")["v0"]
    return p, law, y, v, cap


def outcomes(track, vis, state, when):
    fp, law, pos, vel, cap = setup(vis, state)
    hit, near, path = a.integrate(track, fp, law, pos, vel, cap, when, True)
    ticks = alert_times.first_tick(path, track[2], law["L"])
    if not np.array_equal(hit, ticks > 0) or len(path) != 2400:
        raise ValueError("Inconsistent bumper gaps or missing trajectory")
    return hit, near, ticks


@lru_cache(None)
def control(vis, state):
    # Without a slowdown the advice stays off until the reference report.
    track = a.pt.ba.b.simulator().S.leader_track([0.0, 120.0], [10.0, 10.0])
    return outcomes(track, vis, state, None)[2]


def replay(r):
    row = {f: r[f] for f in KEYS}
    if not a.pt.ba.b.accepted(r):
        return row
    vis = int(r["fog"][-2:])
    first = a.step("report_time", r["report"])
    if first is None or not 0 < first < 2 * len(r["v"]):
        raise ValueError("Missing or invalid report")
    speeds = np.r_[r["v"], r["final_speed"], 0.0]
    track = a.pt.ba.b.simulator().S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    if abs(speeds[0] - 10.0) > 1.0e-6:
        raise ValueError("Unexpected lead speed")
    for state in STATES:
        empty = control(vis, state)
        row[state] = {"constant": encode((empty > 0) & (empty <= first))}
        for method in METHODS:
            hit, near, ticks = outcomes(track, vis, state, a.step(method, r["report"]))
            row[state][method] = dict(
                any_contact=encode(hit), immediate=encode(near), by_report=encode(hit & (ticks <= first))
            )
    return row


def verify(row, ref):
    if any(row[k] != ref[k] for k in KEYS):
        raise ValueError("Mismatched timing or run identifiers")
    if set(row) != set(KEYS) | (set(STATES) if "start" in ref else set()):
        raise ValueError("Invalid conditions or stop status")
    if "start" not in ref:
        return
    for s in STATES:
        part = row[s]
        if set(part) != {"constant", *METHODS}:
            raise ValueError("Incomplete timing pair")
        decode(part["constant"])
        for name in METHODS:
            v = part[name]
            if set(v) != {"immediate", "any_contact", "by_report"}:
                raise ValueError("Incomplete platoon outcomes")
            if np.any(decode(v["by_report"]) & ~decode(v["any_contact"])):
                raise ValueError("Inconsistent contact time")
            decode(v["immediate"])
            if s == "reference" and any(v[k] != ref[name][k] for k in ("any_contact", "immediate")):
                raise ValueError("Baseline outcome changed")


def counts(rows, state):
    active = [r[state] for r in rows if state in r]
    n = 200 * len(active)
    c = dict(
        pairs=200 * len(rows), replays=n, constant=sum(int(p["constant"], 16).bit_count() for p in active)
    )
    for method in METHODS:
        cols = [p[method] for p in active]
        hit, at, near = [
            sum(int(z[k], 16).bit_count() for z in cols)
            for k in ("any_contact", "by_report", "immediate")
        ]
        c[method] = dict(successes=n - hit, by_report=at, contact=hit, joint=n - near)
    pairs = [
        (int(z["report_time"]["any_contact"], 16), int(z["start"]["any_contact"], 16)) for z in active
    ]
    c["gained"] = sum((late & ~early).bit_count() for late, early in pairs)
    c["lost"] = sum((early & ~late).bit_count() for late, early in pairs)
    c["change"] = 100.0 * (c["gained"] - c["lost"]) / c["pairs"]
    return c


def comparison(rows):
    groups = roads.units(a.co.NUSCENES, "log")[0]
    blocks = {s: j for j, g in enumerate(groups) for s in g}
    delta = np.zeros((len(groups), 200), int)
    n = np.zeros(len(groups), int)
    for r in rows:
        j = blocks[r["street"]]
        n[j] += 1
        if "both" in r:
            late, early = (decode(r["both"][m]["any_contact"]).astype(int) for m in METHODS)
            delta[j] += late - early
    if len(n) != 6 or np.any(n == 0):
        raise ValueError("Incomplete road blocks")
    dif = delta.sum(axis=1)
    prob = np.mean([abs(np.dot(k, dif)) >= abs(dif.sum()) for k in product((-1, 1), repeat=6)])
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(6, [1 / 6] * 6, size=10000)
    u = rng.multinomial(200, [0.005] * 200, size=10000)
    d = np.sum((w @ delta) * u, axis=1) / (2 * (w @ n))
    return dict(
        blocks=dif.tolist(), interval=np.percentile(d, [2.5, 97.5]).tolist(), permutation=float(prob)
    )


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(s) for s in stream]


def report(records, simulate=False):
    baseline = a.ff.to_index([r for r in a.read() if r["batch"] == 0])
    data = a.ff.to_index(records)
    if len(data) != 320 or set(data) != set(baseline):
        raise ValueError("Missing or duplicate approaches")
    if simulate:
        inputs = a.co.read()
        drives = a.ff.to_index([r for m in a.co.POLICIES for r in a.pt.runs(inputs, m)])
    for key, row in data.items():
        verify(row, baseline[key])
        if simulate and row != replay(drives[key]):
            raise ValueError("Fresh replay differs from stored results")
    result = {}
    for state in STATES:
        by_policy = {m: counts([r for r in records if r["policy"] == m], state) for m in a.co.POLICIES}
        by_fog = {v: counts([r for r in records if r["fog"] == v], state) for v in a.co.STOP}
        result[state] = dict(all=counts(records, state), policy=by_policy, fog=by_fog)
    result["comparison"] = comparison(records)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), indent=2, allow_nan=False))
