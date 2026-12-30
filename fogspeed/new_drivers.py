"""Replay the real-time braking comparison with independent driver samples.

Use python -m fogspeed.new_drivers for the four batches of 200 platoons each.
Append --simulate to rerun them. All batches reuse the same driving traces.
"""

import argparse
from functools import lru_cache
import gzip
from itertools import product
import json

import numpy as np
from . import braking_advice as ba, braking_traffic as bt, following as ff, cohort as co

FILE = co.RESULTS / "new_drivers.jsonl.gz"
BATCHES = tuple(range(1, 5))
MODES = ("none", "ten", "fixed")


@lru_cache(maxsize=16)
def drivers(j, visibility):
    sim = ba.b.simulator()
    if j not in BATCHES:
        raise ValueError("Unknown driver batch")
    pop = sim.S.population(K=200, N=10, seed=2026122960 + j)
    times = sim.D.sample_T(200, 10, seed=2026122970 + j)
    fp = sim.S.follower_params(pop, visibility, sim.D.CONFIGS_D["d_main"])
    law = dict(sim.C.IDM, T=times)
    v = fp["v0"].copy()
    x, u, status = sim.D.warmup(fp, law, law["s0"] + times * v, v.copy())
    if status["t_warm_run"] != 100 or status["n_warm_crash"] or status["n_warm_lead_crash"]:
        raise ValueError(f"Invalid equilibrium start in group {j} at {visibility} m")
    return fp, law, x, u


def trial(record, j):
    row = dict(batch=j, **{k: record[k] for k in ff.FIELDS})
    if not ba.b.accepted(record):
        return row
    vis = int(row["fog"].strip("SLF"))
    fp, law, x, u = drivers(j, vis)
    v = record["v"] + [record["final_speed"]]
    if v[-1] > 0:
        v.append(0.0)
    sim = ba.b.simulator()
    track = sim.S.leader_track(np.arange(len(v)) * 0.1, v)
    for mode in MODES:
        q = ba.parameters(fp, vis, mode)
        state = sim.D.simulate(track, q, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm")
        if sim.D.init_state_mismatch(state["init_aware"], x, track, fp["rvis"], law["L"]):
            raise ValueError("Driver state disagrees with gap at time zero")
        ff.collapse(state)
        row[mode] = dict(
            immediate=bt.encode(state["conflict"][:, 0]),
            any_contact=bt.encode(np.isfinite(state["impact"]).any(1)),
        )
    return row


def process(rows, model, j):
    r = [x for x in rows if x["policy"] == model and x["phase"] == "delay"]
    co.check(r, [model], ["delay"])
    return [trial(d, j) for d in r if d["arm"] in bt.ARMS]


def batch_info(rows, models):
    records = ff.to_index(rows)
    expected = set(product(models, ("st",), co.NUSCENES, co.STOP, "HJ", bt.ARMS))
    if set(records) != expected or len({t["batch"] for t in rows}) != 1:
        raise ValueError("Missing or mismatched drivers")
    totals = {m: dict(first=[0, 0], joint=[0, 0], contact_free=[0, 0], different=0) for m in MODES}
    count = 0
    for key, r in records.items():
        if key[-1] != bt.ARMS[0]:
            continue
        s = records[key[:-1] + (bt.ARMS[1],)]
        both = "none" in r and "none" in s
        count += int(both)
        for mode, q in totals.items():
            for i, t in enumerate([r, s]):
                if ("none" in t) != (mode in t):
                    raise ValueError("Different qualified approaches")
                if mode not in t:
                    continue
                first = int(bt.decode(t[mode]["immediate"]).sum())
                q["joint"][i] += 200 - first
                q["contact_free"][i] += 200 - int(bt.decode(t[mode]["any_contact"]).sum())
                if both:
                    q["first"][i] += first
            if both:
                q["different"] += int(
                    np.count_nonzero(bt.decode(r[mode]["immediate"]) != bt.decode(s[mode]["immediate"]))
                )
    return dict(pairs=len(rows) // 2, shared=count, rules=totals)


def report(data):
    if len(data) != len(BATCHES) * 640:
        raise ValueError("Unexpected number of replays")
    out = []
    for j in BATCHES:
        rows = [r for r in data if r["batch"] == j]
        entry = batch_info(rows, co.POLICIES)
        by_policy = {m: batch_info([r for r in rows if r["policy"] == m], [m]) for m in co.POLICIES}
        if sum(t["shared"] for t in by_policy.values()) != entry["shared"]:
            raise ArithmeticError("Missing matched stops")
        out.append(dict(batch=j, all=entry, policies=by_policy))
    return out


def read():
    with gzip.open(FILE, "rt", encoding="utf8") as f:
        return [json.loads(z) for z in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    data = read()
    if args.simulate:
        sources = co.read()
        for j in BATCHES:
            observed = ff.to_index(r for r in data if r["batch"] == j)
            repeated = ff.to_index(u for m in co.POLICIES for u in process(sources, m, j))
            if observed != repeated:
                raise ValueError("Differences from stored driver outcomes")
    print(json.dumps(report(data), indent=2))
