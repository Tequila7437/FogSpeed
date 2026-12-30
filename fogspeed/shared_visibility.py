"""What happens when the test vehicle and following drivers receive the same visibility error?

Use python -m fogspeed.shared_visibility for the paired estimates or append
--simulate to replay the same ten followers behind each qualifying stop.
"""

import argparse
import gzip
from itertools import product
import json
import numpy as np
from . import cohort as co, budget as b, braking_traffic as bt, following as ff

FILE = co.RESULTS / "shared_visibility.jsonl.gz"
SCALE = {"g8": 10, "low": 8, "high": 12, "higher": 14}
ERRORS = ("low", "high", "higher")
OUTCOMES = ("contact_free", "joint")


def estimate(visibility, arm):
    if arm not in SCALE or visibility not in (10, 20, 40):
        raise ValueError("Unexpected estimate or fog")
    return visibility * SCALE[arm] // 10


def conditions(arm):
    if arm not in SCALE:
        raise ValueError(arm)
    return tuple(SCALE) if arm == "g8" else ("g8", arm)


def path(row):
    speed = row["v"] + [row["final_speed"]]
    if speed[-1] > 0:
        speed.append(0.0)
    return b.simulator().S.leader_track(np.arange(len(speed)) * 0.1, np.array(speed))


def trial(r):
    result = {k: r[k] for k in ff.FIELDS}
    if not b.accepted(r):
        return result
    vis = int(r["fog"].strip("SLF"))
    sim = b.simulator()
    fp, law, x, u = b.population("nuScenes", vis)
    track = path(r)
    for arm in conditions(r["arm"]):
        target = b.limit(estimate(vis, arm), 10)
        q = b.ad.desired(fp, target)
        state = sim.D.simulate(track, q, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm")
        if sim.D.init_state_mismatch(state["init_aware"], x, track, q["rvis"], law["L"]):
            raise ValueError("Driver gaps and sight distances changed")
        ff.collapse(state)
        result[arm] = dict(
            contact_free=bt.encode(~state["collided"].any(axis=1)),
            joint=bt.encode(~state["conflict"][:, 0]),
        )
    return result


def select(records, model):
    rows = [r for r in records if r["policy"] == model and r["phase"] in ("cross", "bias")]
    co.check(rows, [model], ["cross", "bias"])
    return [r for r in rows if r["kind"] == "st" and r["arm"] in SCALE]


def check(records, data, models):
    ref = ff.to_index(r for m in models for r in select(records, m))
    index = ff.to_index(r for r in data if r["policy"] in models)
    if set(index) != set(ref) or len(index) != 320 * len(models):
        raise ValueError("Incomplete or duplicated records")
    for k, r in index.items():
        good = b.accepted(ref[k])
        if set(r) - set(ff.FIELDS) != (set(conditions(k[-1])) if good else set()):
            raise ValueError("Mismatch between stopping and advice")
        if good:
            for a in conditions(k[-1]):
                for field in OUTCOMES:
                    bt.decode(r[a][field])
    return index


def matrix(rows, models, arm, field, vis=None):
    """Keep test vehicle speed, actual fog, and every driver fixed within a pair."""
    if arm not in ERRORS or field not in OUTCOMES:
        raise ValueError("Unknown contrast")
    n = np.zeros(len(co.NUSCENES), int)
    y = np.zeros((4, len(n), 200), int)
    trials = [("g8", "g8"), (arm, "g8"), ("g8", arm), (arm, arm)]
    for m, scene, fog, seed in product(models, co.NUSCENES, co.STOP, "HJ"):
        if vis is not None and vis != int(fog.strip("SLF")):
            continue
        i = co.NUSCENES.index(scene)
        n[i] += 1
        for j, (ego, followers) in enumerate(trials):
            r = rows[m, "st", scene, fog, seed, ego]
            if followers in r:
                y[j, i] += bt.decode(r[followers][field])
    return n, y


def contrast(n, y, draws):
    both_true, ego, fleet, both = y
    a = bt.effect(n, ego, both, draws)
    c = bt.effect(n, both_true, fleet, draws)
    inter = bt.effect(n, fleet - both_true, both - ego, draws)
    if not np.isclose(a["change"] - c["change"], inter["change"]):
        raise ArithmeticError("Inconsistent interaction")
    return dict(
        cases=int(n.sum()) * 200,
        outcomes=y.sum(axis=(1, 2)).tolist(),
        shared_minus_ego=a,
        followers_minus_accurate=c,
        interaction=dict(change=inter["change"], ci=inter["ci"]),
    )


def report(data, records, draws=10000):
    pool = check(records, data, co.POLICIES)
    all_results = {}
    for arm in ERRORS:
        out = all_results[arm] = {}
        for field in OUTCOMES:
            n, y = matrix(pool, co.POLICIES, arm, field)
            item = contrast(n, y, draws)
            for group, values in (("policies", co.POLICIES), ("visibility", (10, 20, 40))):
                by = {}
                for h in values:
                    m, v = ([h], None) if group == "policies" else (co.POLICIES, h)
                    k, x = matrix(pool, m, arm, field, v)
                    by[h] = dict(cases=int(k.sum()) * 200, outcomes=x.sum(axis=(1, 2)).tolist())
                if not np.array_equal(
                    np.sum([e["outcomes"] for e in by.values()], axis=0), item["outcomes"]
                ):
                    raise ArithmeticError("Subgroups and totals differ")
                item[group] = by
            out[field] = item
    return all_results


def read():
    with gzip.open(FILE, "rt", encoding="utf8") as f:
        return [json.loads(z) for z in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    records = co.read()
    d = read()
    if args.simulate:
        actual = ff.to_index(trial(r) for m in co.POLICIES for r in select(records, m))
        if actual != ff.to_index(d):
            raise ValueError("Paired visibility inputs do not reproduce the replay")
    print(json.dumps(report(d, records), indent=2))
