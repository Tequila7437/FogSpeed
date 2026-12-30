"""When does the immediate follower first encounter a conflict?

Run python -m fogspeed.advice_timing to replay the shared qualifying stops.
"""

from collections import Counter
import argparse
import json

import numpy as np
from . import braking_advice as ba, braking_traffic as bt, cohort as co
from . import sequence as seq, following as ff


def timing(r, ref, rule):
    last = len(r["v"])
    speed = r["v"] + [r["final_speed"]]
    if speed[-1] > 0:
        speed.append(0.0)
    v = int(r["fog"].lstrip("SLF"))
    sim = ba.b.simulator()
    plan = sim.S.leader_track(np.arange(len(speed)) * 0.1, speed)
    fp, law, pos, vel = ba.b.population("nuScenes", v)
    state = sim.D.simulate(
        plan,
        ba.parameters(fp, v, rule),
        idm=law,
        x_init=pos.copy(),
        v_init=vel.copy(),
        model="idm",
        record_first=True,
    )
    first = state["first_tick"]
    stage = seq.categories(first, r["report"], last)
    hit = state["collided"][:, 0]
    if bt.encode(first >= 0) != ref[rule]["immediate"] or bt.encode(hit) != ref[rule]["contact"]:
        raise ValueError("Replay differs from matched outcomes")
    return stage, first, hit


def summarize(data, records, model):
    stored = ff.to_index(r for r in data if r["policy"] == model)
    source = ff.to_index(
        r for r in records if r["policy"] == model and r["phase"] == "delay" and r["arm"] in bt.ARMS
    )
    if stored.keys() != source.keys() or len(source) != 160:
        raise ValueError("Incomplete approach lists")
    result = {}
    for mode in ba.RULES:
        cases = np.zeros((6, 6), int)
        by_vis = Counter()
        changed, contact, speeds = 0, 0, 0
        total = 0
        for k, r in stored.items():
            if k[-1] != bt.ARMS[0] or mode not in r:
                continue
            other = k[:-1] + (bt.ARMS[1],)
            if mode not in stored[other]:
                continue
            total += 1
            a, x, h = timing(source[k], r, mode)
            b, y, i = timing(source[other], stored[other], mode)
            np.add.at(cases, (a, b), 1)
            changed += int(np.count_nonzero(x != y))
            contact += int(h.sum() + i.sum())
            speeds += int(source[k]["v"] != source[other]["v"])
            vis = int(k[3].lstrip("SLF"))
            by_vis[vis, "denom"] += 1
            for j in np.flatnonzero(x >= 0):
                by_vis[vis, int(j)] += 1
        if cases.sum() != total * 200:
            raise ArithmeticError("Wrong denominator")
        result[mode] = dict(
            pairs=total,
            first_conflict=cases.tolist(),
            distinct_speeds=speeds,
            different_times=changed,
            contacts=contact,
            drivers={str(v): {j: n for (w, j), n in by_vis.items() if w == v} for v in (10, 20, 40)},
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=co.POLICIES)
    args = parser.parse_args()
    r, d = co.read(), ba.read()
    print(json.dumps({m: summarize(d, r, m) for m in co.POLICIES if not args.policy or args.policy == m}))
