"""Compare the same followers only while all speed traces are available.

Run python -m fogspeed.common_window for the 20 m empty-road comparisons.
There is no continuation assumption in these counts.
"""

from itertools import product
import json
import numpy as np
from . import cohort as co, following, following_law as law, matched, steering, steering_speed as ss


STREETS = co.EIGHT + co.PANDASET
CASES = {
    "conventional": ("orig", "g8"),
    "calibrated": ("orig", "g8"),
    "steering": ("orig", "g8", "path", "turn"),
}


def trim(rows):
    n = min(120, *(len(r["v"]) for r in rows))
    if n < 1:
        raise ValueError("No common observation time")
    return n


def choose(records, policy, group):
    if group == "steering":
        rows = [
            r
            for r in records
            if r["policy"] == policy
            and r["kind"] == "nl"
            and r["street"] in STREETS
            and r["fog"] == "LF20"
            and r["seed"] == "R68"
        ]
    else:
        fog = {"conventional": "S20", "calibrated": "LF20"}[group]
        rows = [r for r in following.select(records, policy, "empty") if r["fog"] == fog]
    pool = {(r["street"], r["arm"]): r for r in rows}
    if len(pool) != len(rows) or pool.keys() != set(product(STREETS, CASES[group])):
        raise ValueError("Expect one recorded trace per street and configuration")
    for s in STREETS:
        subset = {a: pool[s, a] for a in CASES[group]}
        if len({co.identity(r)[:-1] for r in subset.values()}) != 1:
            raise ValueError("Unmatched weather or seed")
        yield s, subset, trim(subset.values())


def simulate(r, n, keep=0):
    if n <= 0 or n > min(120, len(r["v"])) or r["fog"] not in ("S20", "LF20"):
        raise ValueError("Window extends beyond the recording")
    # Interpolate only from observations made by the end of the shared window.
    v = np.asarray(r["v"] + [r["final_speed"]], float)[: n + 1]
    t = np.cumsum(np.r_[0.0, np.full(n, 0.1)])
    sim = law.simulator()
    if sim.C.DT != 0.05:
        raise ValueError("Unexpected platoon time step")
    track = sim.S.leader_track(t, v, horizon=0.1 * n)
    if len(track[0]) != 2 * n + 1 or not np.isclose(track[0][-1], 0.1 * n):
        raise ValueError("Wrong time support")
    fp, params, x, u = law.initial("nuScenes", 20, "standard")
    state = sim.D.simulate(track, fp, idm=params, x_init=x.copy(), v_init=u.copy(), keep_traj=keep)
    return state


def counts(state):
    z = law.score(state)
    first, total = z["counts"][0]
    return dict(first=first, total=total, contacts=z["contacts"][1])


def replay(records, policy, group):
    out = {}
    for s, subset, n in choose(records, policy, group):
        entry = dict(steps=n)
        for a, r in subset.items():
            entry[a] = counts(simulate(r, n))
            if entry[a]["total"] > r["followers"]["hold"]:
                raise ValueError("More events than over the complete replay")
        out[s] = entry
    return out


def summarize(data, group, draws=10000):
    table = {}
    for m, values in data.items():
        if set(values) != set(STREETS):
            raise ValueError("Incomplete streets")
        n = [v["steps"] for v in values.values()]
        if min(n) < 1 or max(n) > 120:
            raise ValueError("Invalid duration")
        for name, (a, b) in ss.PAIRS.items():
            if b not in CASES[group]:
                continue
            record = dict(min=min(n) / 10, median=float(np.median(n)) / 10, max=max(n) / 10)
            for k, den in [("total", 2000), ("first", 200), ("contacts", 2000)]:
                rows = [(s, v[a][k] / den, v[b][k] / den) for s, v in values.items()]
                record[k] = law.by_street(rows, draws)
            table[m + "/" + name] = record
    adj = matched.holm({k: o["total"]["p"] for k, o in table.items()})
    for k, z in table.items():
        z["total"]["holm"] = adj[k]
    return table


def calculate(records, group):
    data = {m: replay(records, m, group) for m in co.POLICIES}
    return dict(streets=data, comparison=summarize(data, group))


if __name__ == "__main__":
    pool = co.read()
    turns = ss.combine(steering.read(), ss.read())
    print(
        json.dumps(
            {g: calculate(turns if g == "steering" else pool, g) for g in CASES},
            indent=2,
            allow_nan=False,
        )
    )
