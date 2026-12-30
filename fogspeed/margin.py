"""Check stopping margins against the first contact in each simulated queue.

Run python -m fogspeed.margin. Use --simulate to replay the four driver batches.
The calculation uses driver parameters for analysis after the experiment.
"""

import argparse
import gzip
import json
import numpy as np
from . import queue as q, new_drivers as nd, travel as tv
from . import cohort as co, following as ff, braking_traffic as bt

FILE = co.RESULTS / "queue_drivers.jsonl.gz"


def short(fp):
    v, r, t = fp["v0"], fp["rvis"], fp["tau"]
    if (
        v.shape != r.shape
        or r.shape != t.shape
        or not all(np.isfinite(x).all() and np.min(x) > 0 for x in (v, r, t))
    ):
        raise ValueError("Invalid speed, sight distance or reaction time")
    return v * t + v * v / (2 * 3.4) > r


def replay(r, j):
    z = dict(batch=j, last=2 * len(r["v"]), **{k: r[k] for k in ff.FIELDS})
    if not tv.ba.b.accepted(r):
        return z
    v = int(r["fog"].strip("SLF"))
    sim = tv.ba.b.simulator()
    lead = tv.sv.path(r)
    fp, law, x, u = nd.drivers(j, v)
    for a in tv.RULES:
        p = tv.ba.parameters(fp, v, a)
        out = sim.D.simulate(
            lead, p, idm=law, x_init=x.copy(), v_init=u.copy(), keep_traj=200, model="idm"
        )
        times = np.min(np.where(out["collided"], out["t_crash"], 121.0), axis=1)
        ticks = np.rint(np.where(times > 120, -1.0, times * 20.0)).astype(int)
        z[a] = [[h, int(ticks[h]), i, b] for h, i, b in q.identify(ticks, lead, out, u)]
        del out
    return z


def validate(data, ref, j):
    sample = ff.to_index(r for r in ref if r["batch"] == j and r["arm"] == "tight")
    index = ff.to_index(r for r in data if r["batch"] == j)
    if len(index) != 320 or set(sample) != set(index):
        raise ValueError("Different replays")
    for k, r in index.items():
        for mode in tv.RULES:
            if (mode in r) != (mode in sample[k]):
                raise ValueError("Different stops")
            if mode not in r:
                continue
            expected = np.flatnonzero(bt.decode(sample[k][mode]["any_contact"])).tolist()
            if [h[0] for h in r[mode]] != expected:
                raise ValueError("Different sets of contacts")
            for h, t, i, z in r[mode]:
                if t < 1 or t > 2400 or not (1 <= i <= 11) or ((i == 11) != (z is None)):
                    raise ValueError("Invalid first contact")
    return index


def margin_counts(risk, first):
    n = int(risk.sum())
    g = int(np.sum(risk.any(1)))
    a, b, c, d = 0, 0, 0, 0
    for j, _, i, _ in first:
        b += int(risk[j].any())
        if i > risk.shape[1]:
            d += 1
        else:
            a += int(risk[j, i - 1])
            c += 1
    return np.array(
        [[a, n], [c - a, risk.size - n], [b, g], [len(first) - b, len(risk) - g], [d, len(first)]]
    )


def describe(idx, j, models, mode):
    scheduled = len(models) * 80 * 200
    done = 0
    table = {v: np.zeros((5, 2), int) for v in tv.VIS}
    travel = np.zeros((2, 4), int)
    affected = set()
    for v in tv.VIS:
        p = tv.ba.parameters(nd.drivers(j, v)[0], v, mode)
        sign = short(p)
        for k, r in idx.items():
            if k[0] not in models or int(k[3].strip("SLF")) != v or mode not in r:
                continue
            done += 1
            table[v] += margin_counts(sign, r[mode])
            for h, t, i, state in r[mode]:
                slot = int(t > r["last"])
                travel[slot, 0] += 1
                travel[slot, 1] += int(1 < i <= 10)
                travel[slot, 2] += int(state == 1)
                travel[slot, 3] += int(i == 11)
                affected.add(h)
    if sum(int(z[4, 1]) for z in table.values()) != travel[:, 0].sum():
        raise ArithmeticError("Missing contact")
    joint = done * 200 - np.cumsum(travel[:, 0])
    return dict(
        cases=scheduled,
        qualifying=done,
        contact_free=joint.tolist(),
        first=travel.tolist(),
        platoons=len(affected),
        margins={v: u.tolist() for v, u in table.items()},
    )


def report(data, ref):
    if len(data) != len(nd.BATCHES) * 320:
        raise ValueError("Unexpected number of trajectories")
    result = {}
    for j in nd.BATCHES:
        idx = validate(data, ref, j)
        result[j] = {
            k: {m: describe(idx, j, models, m) for m in tv.RULES}
            for k, models in [("all", co.POLICIES)] + [(m, [m]) for m in co.POLICIES]
        }
    return result


def read():
    with gzip.open(FILE, "rt", encoding="utf-8") as f:
        return [json.loads(z) for z in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    rows = read()
    if args.simulate:
        records = co.read()
        for j in nd.BATCHES:
            idx = ff.to_index(r for r in rows if r["batch"] == j)
            actual = ff.to_index(replay(r, j) for m in co.POLICIES for r in tv.select(records, m))
            if actual != idx:
                raise ValueError("Contact timing differs")
    print(json.dumps(report(rows, nd.read()), indent=2))
