"""Replay identical real-time stops with visibility-based advice to following drivers.

Run python -m fogspeed.braking_advice for the paired estimates. Add --simulate
to recompute all four conditions for both braking rules from the speed traces.
"""

import argparse
import gzip
from itertools import product
import json
import numpy as np

from . import budget as b, braking_traffic as bt, equal_speed as es
from . import cohort as co, following as ff

FILE = co.RESULTS / "braking_advice.jsonl.gz"
RULES = ("none", "single", "ten", "fixed")
FIELDS = ("immediate", "contact", "any", "any_contact")


def parameters(fp, visibility, rule):
    if rule == "none":
        return fp
    if rule in ("single", "ten"):
        return b.ad.desired(fp, b.limit(visibility, 1 if rule == "single" else 10))
    if rule == "fixed":
        return dict(fp, v0=es.fixed(fp["v0"], "nuScenes"))
    raise ValueError(rule)


def replay(r):
    fields = {k: r[k] for k in (*ff.FIELDS, "report")}
    if not b.accepted(r):
        return fields
    vis = int(r["fog"].lstrip("SLF"))
    sim = b.simulator()
    fp, law, x, v = b.population("nuScenes", vis)
    velocity = r["v"] + [r["final_speed"]]
    if velocity[-1] > 0:
        velocity.append(0.0)
    lead = sim.S.leader_track(np.arange(len(velocity)) * 0.1, velocity)
    for rule in RULES:
        q = parameters(fp, vis, rule)
        state = sim.D.simulate(lead, q, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
        if sim.D.init_state_mismatch(state["init_aware"], x, lead, q["rvis"], law["L"]):
            raise ValueError("Inconsistent initialization")
        ff.collapse(state)
        conflict, contact = state["conflict"], state["collided"]
        if not np.array_equal(contact, np.isfinite(state["impact"])) or np.any(contact & ~conflict):
            raise ValueError("Inconsistent contact indicators")
        fields[rule] = dict(
            zip(FIELDS, map(bt.encode, (conflict[:, 0], contact[:, 0], conflict.any(1), contact.any(1))))
        )
    return fields


def process(records, model):
    subset = [r for r in records if r["phase"] == "delay" and r["policy"] == model]
    co.check(subset, [model], ["delay"])
    for r in subset:
        if r["arm"] in bt.ARMS:
            yield replay(r)


def validate(data, reference, models):
    rows = ff.to_index(data)
    ref = ff.to_index(r for r in reference if r["policy"] in models)
    keys = set(product(models, ("st",), co.NUSCENES, co.STOP, "HJ", bt.ARMS))
    if set(rows) != keys or set(ref) != keys:
        raise ValueError("Incomplete approach lists")
    for k, r in rows.items():
        t = ref[k]
        if r["report"] != t["report"]:
            raise ValueError("Different observer input")
        observed = "immediate" in t
        for rule in RULES:
            if (rule in r) != observed:
                raise ValueError("Incomplete replay")
            if not observed:
                continue
            if rule == "none" and any(r[rule][a] != t[a] for a in bt.FIELDS):
                raise ValueError("Reference platoons differ")
            im, contact, any_conflict, any_contact = [bt.decode(r[rule][f]) for f in FIELDS]
            if np.any(
                (contact & ~im)
                | (contact & ~any_contact)
                | (im & ~any_conflict)
                | (any_contact & ~any_conflict)
            ):
                raise ValueError("Conflicts and contacts disagree")
    return rows


def paired(rows, models, left, right, aligned=False, vis=None, draws=0):
    """Score joint events for every approach and conflicts among paired qualifying stops."""
    conditions = (left, right)
    n = len(co.NUSCENES)
    counts, shared = np.zeros((2, n), int)
    joint, free, immediate = np.zeros((3, 2, n, 200), int)
    for m, s, f, h in product(models, co.NUSCENES, co.STOP, "HJ"):
        if vis is not None and int(f.lstrip("SLF")) != vis:
            continue
        a, b0 = (rows[m, "st", s, f, h, arm] for arm in bt.ARMS)
        if aligned and a["report"] != b0["report"]:
            continue
        i = co.NUSCENES.index(s)
        counts[i] += 1
        retain = "none" in a and "none" in b0
        shared[i] += int(retain)
        for j, (arm, rule) in enumerate(conditions):
            r = rows[m, "st", s, f, h, arm]
            if rule not in RULES:
                raise ValueError(rule)
            if rule in r:
                events = r[rule]
                flags = bt.decode(events["immediate"])
                joint[j, i] += ~flags
                free[j, i] += ~bt.decode(events["any_contact"])
                if retain:
                    immediate[j, i] += flags

    def estimate(total, x):
        if not total.sum():
            return None
        if draws:
            return bt.effect(total, *x, draws)
        return dict(
            left=int(x[0].sum()),
            right=int(x[1].sum()),
            n=int(total.sum()) * 200,
            change=int(x[1].sum() - x[0].sum()) / (int(total.sum()) * 200),
        )

    return dict(
        joint=estimate(counts, joint),
        contact_free=estimate(counts, free),
        conflict=estimate(shared, immediate),
    )


def report(data, reference, draws=10000):
    rows = validate(data, reference, co.POLICIES)
    ref, limit = bt.ARMS
    pairs = {rule: ((ref, rule), (limit, rule)) for rule in RULES}
    pairs["combined"] = ((ref, "none"), (limit, "ten"))
    pairs["matched"] = ((limit, "fixed"), (limit, "ten"))
    out = {}
    for k, models in [(m, [m]) for m in co.POLICIES] + [("pooled", co.POLICIES)]:
        out[k] = {}
        for tag, (l, r) in pairs.items():
            full = paired(rows, models, l, r, draws=draws if k == "pooled" else 0)
            sub = {str(v): paired(rows, models, l, r, vis=v) for v in (10, 20, 40)}
            same = paired(rows, models, l, r, aligned=True)
            for field, t in full.items():
                for p in ("n", "left", "right"):
                    if (t[p] if t else 0) != sum(z[field][p] for z in sub.values() if z[field]):
                        raise ValueError("Inconsistent visibility denominators")
            out[k][tag] = dict(full=full, aligned=same, by_visibility=sub)
    return out


def read():
    with gzip.open(FILE, "rt", encoding="utf-8") as stream:
        return [json.loads(z) for z in stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    items = read()
    if args.simulate:
        records = co.read()
        verified = [r for m in co.POLICIES for r in process(records, m)]
        if ff.to_index(items) != ff.to_index(verified):
            raise ValueError("Replayed events differ")
    print(json.dumps(report(items, bt.read()), indent=2, allow_nan=False))
