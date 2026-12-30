"""Separate speed control on the test vehicle from speed advice to its followers.

Run python -m fogspeed.coordination for the four paired combinations. Add
--simulate to rerun the car-following model from the released driving traces.
"""

import argparse
from itertools import product
import json

import numpy as np

from . import braking_advice as ba, braking_traffic as bt, cohort as co
from . import following as ff, matched, participation as pt, roads

FILE = co.RESULTS / "coordination.jsonl.gz"
ARMS = ("orig", "tight")
RULES = ("none", "ten")
FIELDS = ("any_contact", "immediate", "any")
CELLS = tuple(product(ARMS, RULES))
NAMES = ("Neither", "Advice", "Layer", "Both")
EFFECTS = {
    "advice_original": (-1, 1, 0, 0),
    "advice_layer": (0, 0, -1, 1),
    "layer_no_advice": (-1, 0, 1, 0),
    "layer_advice": (0, -1, 0, 1),
    "both_vs_neither": (-1, 0, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def keys(models):
    return set(product(models, ("st",), co.NUSCENES, co.STOP, "HJ", ARMS))


def select(records, models):
    """Match the original and real-time leader trajectories before replay."""
    if not models or len(set(models)) != len(models) or not set(models) <= set(co.POLICIES):
        raise ValueError("Unknown or repeated policy")
    phases = {"cross": "orig", "delay": "tight"}
    rows = [r for r in records if r["policy"] in models and r["phase"] in phases]
    co.check(rows, models, tuple(phases))
    index = ff.to_index(r for r in rows if r["kind"] == "st" and phases[r["phase"]] == r["arm"])
    if set(index) != keys(models):
        raise ValueError("Incomplete leader pairs")
    return index


def replay(row, rules=RULES):
    """Keep initial positions, speeds, reaction times and visual ranges fixed."""
    result = {k: row[k] for k in ff.FIELDS}
    if row["kind"] != "st" or row["arm"] not in ARMS or rules not in (RULES, RULES[:1], RULES[1:]):
        raise ValueError("Unexpected trajectory or advice")
    if not ba.b.accepted(row):
        return result
    vis = int(row["fog"].lstrip("LSF"))
    fp, law, x, v = ba.b.population("nuScenes", vis)
    sim = ba.b.simulator()
    speed = [*row["v"], row["final_speed"]]
    if speed[-1] > 0:
        speed.append(0.0)
    lead = sim.S.leader_track(np.arange(len(speed)) * 0.1, speed)
    for rule in rules:
        p = ba.parameters(fp, vis, rule)
        state = sim.D.simulate(lead, p, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
        if sim.D.init_state_mismatch(state["init_aware"], x, lead, p["rvis"], law["L"]):
            raise ValueError("Initial gaps and visibility disagree")
        summary = ff.collapse(state)
        conflict, hit = state["conflict"], np.isfinite(state["impact"])
        if not np.array_equal(hit, state["collided"]) or np.any(hit & ~conflict):
            raise ValueError("Invalid contact flags")
        if rule == "none" and (200 - summary["conflict"][0], summary["all_free"]) != (
            row["first_free"],
            row["all_free"],
        ):
            raise ValueError("Control conflicts changed")
        result[rule] = dict(
            zip(FIELDS, map(bt.encode, (hit.any(1), conflict[:, 0], conflict.any(1))), strict=True)
        )
    return result


def read():
    return co.read(FILE)


def validate(rows, source, models):
    index = ff.to_index(rows)
    if set(index) != keys(models) or set(index) != set(source):
        raise ValueError("Missing or repeated approaches")
    original = ff.to_index(r for r in ff.read() if r["arm"] == "orig" and r["kind"] == "st")
    realtime = ff.to_index(r for r in ba.read() if r["arm"] == "tight")
    for k, row in index.items():
        accepted = ba.b.accepted(source[k])
        if set(row) != set(ff.FIELDS).union(RULES if accepted else ()):
            raise ValueError("Unexpected replay or missing advice")
        if k[-1] == "orig":
            old = original[k]["stop"]
            if accepted != (old is not None):
                raise ValueError("Original stops disagree")
            if accepted and (
                int(row["none"]["immediate"], 16).bit_count() != old["conflict"][0]
                or 200 - int(row["none"]["any"], 16).bit_count() != old["all_free"]
            ):
                raise ValueError("Original conflicts disagree")
        else:
            ref = realtime[k]
            if accepted != ("none" in ref):
                raise ValueError("Real-time stops disagree")
            if accepted and any(row[m][f] != ref[m][f] for m, f in product(RULES, FIELDS)):
                raise ValueError("Real-time platoons disagree")
    return index


def matrix(index, models):
    """Axes are policy, street, fog, seed, combination, endpoint and platoon."""
    if set(index) != keys(models):
        raise ValueError("Unpaired traffic sample")
    shape = (len(models), len(co.NUSCENES), len(co.STOP), 2)
    scores = np.zeros(shape + (4, 3, 200), np.int8)
    stops = np.zeros(shape + (2,), bool)
    for m, s, f, j in np.ndindex(shape):
        base = (models[m], "st", co.NUSCENES[s], co.STOP[f], "HJ"[j])
        for i, (a, policy) in enumerate(CELLS):
            r = index[base + (a,)]
            if ("ten" in r) != ("none" in r):
                raise ValueError("Advice changed the stop")
            if policy in r:
                stops[m, s, f, j, i // 2] = True
                if set(r[policy]) != set(FIELDS):
                    raise ValueError("Missing platoon outcome")
                hit, first, any_conflict = [bt.decode(r[policy][q]) for q in FIELDS]
                if np.any((hit | first) & ~any_conflict):
                    raise ValueError("A contact or immediate conflict requires a conflict")
                scores[m, s, f, j, i] = ~np.stack([hit, first, any_conflict])
    return scores, stops


def rates(x):
    total = int(x.size // (4 * 3))
    counts = x.reshape(-1, 4, 3, 200).sum(axis=(0, 3))
    return {
        "pairs": total,
        "counts": counts.tolist(),
        "rates": (counts / total).tolist() if total else None,
    }


def blocks(d):
    units = roads.units(co.NUSCENES, "log")[0]
    means = np.array([d[[co.NUSCENES.index(s) for s in group]].mean() for group in units])
    return {
        "groups": means.tolist(),
        "group_median": float(np.median(means)),
        "group_sign": [int((np.sign(means) == n).sum()) for n in (-1, 0, 1)],
    }


def analyze(scores, stops, models, draws=10000):
    result = {}
    pvalues = {}
    for name in (*models, "all"):
        indices = list(range(len(models))) if name == "all" else [models.index(name)]
        y, t = scores[indices], stops[indices]
        obs = rates(y)
        obs["stops"] = t.reshape(-1, 2).sum(axis=0).tolist()
        obs["joint_stops"] = rates(y[t.all(-1)])
        obs["fog"] = {f: rates(y[:, :, i]) for i, f in enumerate(co.STOP)}
        cells = y.mean(axis=(0, 2, 3)).transpose(1, 2, 0, 3)
        obs["intervals"] = [[pt.contrast(row, draws)["ci"] for row in cell] for cell in cells]
        effects = {}
        for k, weight in EFFECTS.items():
            change = np.einsum("i,ijp->jp", weight, cells[:, 0])
            effects[k] = dict(pt.contrast(change, draws), **blocks(change))
        obs["effects"] = effects
        if name != "all":
            pvalues[name] = effects["interaction"]["p"]
        result[name] = obs
    result["holm"] = matched.holm(pvalues)
    return result


def report(rows, records):
    models = co.POLICIES
    x, t = matrix(validate(rows, select(records, models), models), models)
    return analyze(x, t, models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    records = co.read()
    saved = read()
    if args.simulate:
        expected = ff.to_index(saved)
        for k, r in select(records, co.POLICIES).items():
            if replay(r) != expected[k]:
                raise ValueError(f"Different traffic response for {k}")
    result = report(saved, records)
    print("Leader and follower interventions in order:", *NAMES)
    for name in (*co.POLICIES, "all"):
        obs = result[name]
        print(name, "approaches that qualify", obs["stops"])
        print(name, "successes out of", obs["pairs"], [v[0] for v in obs["counts"]])
        print(name, "change in the gain from advice", json.dumps(obs["effects"]["interaction"]))
    print("Adjusted interaction probabilities", result["holm"])


if __name__ == "__main__":
    main()
