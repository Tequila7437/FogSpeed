"""Which followers face a conflict when the tracker limits waypoint distances?

Run python -m fogspeed.braking_traffic. Add --simulate to repeat the replays.
Each bit identifies one of 200 matched platoons, always in the same order.
"""

from argparse import ArgumentParser
import gzip
from itertools import product
import json

import numpy as np
from . import cohort as co, following as ff, roads
from .approach import accepted, start

FILE = co.RESULTS / "braking_traffic.jsonl.gz"
ARMS = ("realtime", "tight")
FIELDS = ("immediate", "contact", "any")


def encode(s):
    x = np.asarray(s)
    if x.shape != (200,) or x.dtype != bool:
        raise ValueError("Expected 200 binary outcomes")
    return np.packbits(x).tobytes().hex()


def decode(s):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(s), dtype=np.uint8)).astype(bool)
    if bits.size != 200:
        raise ValueError("Unexpected number of platoons")
    return bits


def replay(r):
    entry = {f: r[f] for f in ff.FIELDS}
    entry["report"] = r["report"]
    if not accepted(r):
        if r["first_free"] or r["all_free"]:
            raise ValueError("Unsuccessful approach contributed to joint success")
        return entry
    sim = ff.simulator()
    v = r["v"] + [r["final_speed"]]
    if v[-1] > 0:
        v.append(0.0)
    track = sim.S.leader_track(np.arange(len(v)) * 0.1, np.asarray(v))
    fp, model, x, s = start(int(r["fog"].lstrip("SLF")))
    state = sim.D.simulate(track, fp, idm=model, x_init=x.copy(), v_init=s.copy(), model="idm")
    if sim.D.init_state_mismatch(state["init_aware"], x, track, fp["rvis"], model["L"]):
        raise ValueError("Inconsistent visibility at the start")
    checks = ff.collapse(state)
    if (200 - checks["conflict"][0], checks["all_free"]) != (r["first_free"], r["all_free"]):
        raise ValueError("Mismatch with original counts")
    flags = state["conflict"]
    return dict(
        entry,
        immediate=encode(flags[:, 0]),
        contact=encode(np.isfinite(state["impact"][:, 0])),
        any=encode(flags.any(axis=1)),
    )


def prepare(records, models):
    rows = [r for r in records if r["phase"] == "delay" and r["policy"] in models]
    co.check(rows, models, ["delay"])
    return [replay(r) for r in rows if r["arm"] in ARMS]


def effect(counts, left, right, draws):
    """Resample groups of scenes and platoons in pairs across all conditions."""
    if not counts.sum():
        return None
    w, units = roads.draw_sums(co.NUSCENES, "log", draws=draws)
    delta = right - left
    n = w @ counts
    good = n > 0
    rate = (w[good] @ delta) / n[good, None]
    selected = np.random.default_rng(2026122904).integers(0, 200, (draws, 200))
    rates = np.take_along_axis(rate, selected[good], axis=1).mean(axis=1)
    divisions = [[co.NUSCENES.index(i) for i in g] for g in units]
    groups = [int(delta[ix].sum()) for ix in divisions if counts[ix].sum()]
    total = int(counts.sum()) * 200
    return dict(
        changes=groups,
        left=int(left.sum()),
        right=int(right.sum()),
        n=total,
        change=int(delta.sum()) / total,
        ci=np.percentile(rates, [2.5, 97.5]).tolist(),
        valid=int(good.sum()),
    )


def compare(data, models, draws=10000, same_time=False):
    rows = ff.to_index(r for r in data if r["policy"] in models)
    keys = list(product(models, ("st",), co.NUSCENES, co.STOP, "HJ"))
    if set(rows) != {k + (a,) for k, a in product(keys, ARMS)}:
        raise ValueError("Missing approach or unregistered arm")
    size = len(co.NUSCENES)
    joint, any_free = np.zeros((2, 2, size, 200), int)
    shared_scores = np.zeros((len(FIELDS), 2, size, 200), int)
    all_n, shared_n = np.zeros((2, size), int)
    gained, lost, better, worse, added, removed = (0,) * 6
    for key in keys:
        a, b = [rows[key + (arm,)] for arm in ARMS]
        if same_time and a["report"] != b["report"]:
            continue
        i = co.NUSCENES.index(key[2])
        all_n[i] += 1
        pair = []
        for j, r in enumerate([a, b]):
            if "immediate" not in r:
                if set(r).intersection(FIELDS):
                    raise ValueError("Partial replay")
                pair.append(None)
                continue
            x = np.stack([decode(r[k]) for k in FIELDS])
            if np.any(x[1] & ~x[0]) or np.any(x[0] & ~x[2]):
                raise ValueError("Inconsistent conflict and contact indicators")
            pair.append(x)
            joint[j, i] += ~x[0]
            any_free[j, i] += ~x[2]
        x, y = pair
        if x is None and y is not None:
            added += 1
            gained += int((~y[0]).sum())
        elif x is not None and y is None:
            removed += 1
            lost += int((~x[0]).sum())
        elif x is not None and y is not None:
            shared_n[i] += 1
            shared_scores[:, 0, i] += x
            shared_scores[:, 1, i] += y
            better += int((x[0] & ~y[0]).sum())
            worse += int((~x[0] & y[0]).sum())
    if gained - lost + better - worse != int(joint[1].sum() - joint[0].sum()):
        raise ValueError("Joint outcomes do not balance")
    return dict(
        n=int(all_n.sum()),
        shared=int(shared_n.sum()),
        added=added,
        removed=removed,
        gained=gained,
        lost=lost,
        conflict_removed=better,
        conflict_added=worse,
        joint=effect(all_n, *joint, draws),
        platoon=effect(all_n, *any_free, draws),
        matched={k: effect(shared_n, *z, draws) for k, z in zip(FIELDS, shared_scores)},
    )


def report(data, draws=10000):
    return {
        f"{key}/{rule}": compare(data, models, draws, same_time=rule == "aligned")
        for key, models in [(m, [m]) for m in co.POLICIES] + [("pooled", co.POLICIES)]
        for rule in ("all", "aligned")
    }


def read():
    with gzip.open(FILE, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    result = read()
    if args.simulate:
        repeated = prepare(co.read(), co.POLICIES)
        if ff.to_index(result) != ff.to_index(repeated):
            raise ValueError("Follower trajectories do not reproduce the archived events")
    print(json.dumps(report(result), indent=2, allow_nan=False))
