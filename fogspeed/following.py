"""Locate conflicts within ten-vehicle platoons using the matched driving records.

Run python -m fogspeed.following to read the position counts or supply --simulate
to repeat the simulations. The immediate follower is position one.
"""

import argparse
from collections import defaultdict
import gzip
import json
from itertools import product

import numpy as np

from . import cohort as co
from .approach import accepted, start
from .traffic import simulator, track

STAGES = {"empty": ("conventional", "fog", "transfer", "panda"), "approach": ("cross", "report")}
PAIR = (("orig", "g8"), ("g8", "late1"), ("g8", "late2"), ("g8", "late3"))
ARMS = ("orig", "g8", "late1", "late2", "late3")
FIELDS = ("policy", "kind", "street", "fog", "seed", "arm")
RESULT = co.RESULTS / "positions.jsonl.gz"


def collapse(state):
    contact = np.isfinite(state["impact"])
    conflict = np.asarray(state["conflict"])
    if contact.shape != conflict.shape or conflict.shape != (200, 10):
        raise ValueError("Expected a 200 by 10 set of follower outcomes")
    recomputed = (state["min_ttc"] < 1.5) | (state["max_drac"] > 3.4) | contact
    if not np.array_equal(conflict, recomputed):
        raise ValueError("Conflict thresholds or contact do not match")
    return {
        "conflict": conflict.sum(0).tolist(),
        "contact": contact.sum(0).tolist(),
        "all_free": int((~conflict.any(1)).sum()),
    }


def trace(row, mode):
    if row["kind"] == "st" and not accepted(row):
        raise ValueError("An approach must meet the stopping criteria before replay")
    sim = simulator()
    v = np.asarray([*row["v"], row["final_speed"]], float)
    if mode == "stop" and row["kind"] == "st":
        t = np.arange(v.size) * 0.1
        if v[-1] > 0:
            v = np.r_[v, 0.0]
            t = np.r_[t, t[-1] + 0.1]
        lead = sim.S.leader_track(t, v)
    elif mode in {"hold", "leave"} and row["kind"] == "nl":
        t = np.cumsum(np.r_[0.0, np.full(v.size - 1, 0.1)])
        lead = track(sim, t, v, row["outcome"], mode)
    else:
        raise ValueError("Unexpected road condition or continuation")
    fp, model, x, s = start(int(row["fog"].lstrip("SLF")))
    state = sim.D.simulate(lead, fp, idm=model, x_init=x.copy(), v_init=s.copy(), model="idm")
    if sim.D.init_state_mismatch(state["init_aware"], x, lead, fp["rvis"], model["L"]):
        raise ValueError("Initial visibility and positions disagree")
    out = collapse(state)
    if mode == "stop":
        if (200 - out["conflict"][0], out["all_free"]) != (row["first_free"], row["all_free"]):
            raise ValueError("Stopping outcomes changed")
    elif sum(out["conflict"]) != row["followers"][mode]:
        raise ValueError("The conflict count differs from the original simulation")
    return out


def select(records, policy, stage):
    if policy not in co.POLICIES:
        raise ValueError(policy)
    pool = [x for x in records if x["phase"] in STAGES[stage] and x["policy"] == policy]
    co.check(pool, [policy], STAGES[stage])
    if stage == "empty":
        rows = [r for r in pool if r["fog"] in ("S20", "LF20") and r["street"] in co.EIGHT + co.PANDASET]
        if len(rows) != 76 or not all("followers" in r and r["kind"] == "nl" for r in rows):
            raise ValueError("Missing or duplicated empty-street traces")
    else:
        rows = [r for r in pool if r["kind"] == "st"]
        if len(rows) != 400 or not all("first_free" in r for r in rows):
            raise ValueError("Missing or duplicated approaches")
    return rows


def process(rows):
    for r in rows:
        info = {k: r[k] for k in FIELDS}
        if r["kind"] == "st":
            info["stop"] = trace(r, "stop") if accepted(r) else None
        else:
            for mode in ("hold", "leave"):
                info[mode] = trace(r, mode)
        yield info


def to_index(rows):
    mapping = {}
    for r in rows:
        key = tuple(r[k] for k in FIELDS)
        if key in mapping:
            raise ValueError("Duplicate position record")
        mapping[key] = r
    return mapping


def check_counts(records, positions, policy, stage):
    index = to_index(positions)
    reference = to_index(select(records, policy, stage))
    if set(index) != set(reference):
        raise ValueError("Position records do not cover the same drives")
    for key, r in reference.items():
        for mode in ("stop",) if stage == "approach" else ("hold", "leave"):
            val = index[key][mode]
            if mode == "stop" and not accepted(r):
                if val is not None or r["first_free"] or r["all_free"]:
                    raise ValueError("An unsuccessful approach was assigned followers")
                continue
            hits, contact = [np.asarray(val[k]) for k in ("conflict", "contact")]
            if (
                hits.shape != (10,)
                or contact.shape != (10,)
                or not (0 <= contact).all()
                or not (contact <= hits).all()
                or hits.max() > 200
            ):
                raise ValueError("Invalid count at a follower position")
            if not (max(0, 200 - hits.sum()) <= val["all_free"] <= 200 - hits.max()):
                raise ValueError("Inconsistent number of platoons without conflict")
            if mode == "stop":
                if (200 - hits[0], val["all_free"]) != (r["first_free"], r["all_free"]):
                    raise ValueError("Inconsistent joint success counts")
            elif sum(hits) != r["followers"][mode]:
                raise ValueError("Inconsistent number of conflicts")
    return len(reference)


def rates(group, cohort, mode, left, right, draws=10000):
    # Sum over paired approaches within each street before drawing entire streets.
    n = np.zeros(len(cohort), int)
    totals = np.zeros((len(cohort), 2, 2, 10), int)
    keys = defaultdict(dict)
    for r in group:
        if r["arm"] not in (left, right):
            continue
        key = r["street"], r["fog"], r["seed"]
        if r["arm"] in keys[key]:
            raise ValueError("Repeated drive")
        keys[key][r["arm"]] = r[mode]
    if not keys:
        raise ValueError("Empty comparison")
    for key, arms in sorted(keys.items()):
        if set(arms) != {left, right}:
            raise ValueError("Missing member of a drive pair")
        if None in arms.values():
            continue
        j = cohort.index(key[0])
        n[j] += 1
        for i, arm in enumerate((left, right)):
            totals[j, i] += np.array([arms[arm][k] for k in ("conflict", "contact")])
    result = {"all": len(keys), "shared": int(n.sum()), "streets": int((n > 0).sum())}
    if n.sum() == 0:
        return result
    rng = np.random.default_rng(20261214)
    blocks = []
    for subset in (co.NUSCENES, co.PANDASET):
        ids = np.asarray([i for i, s in enumerate(cohort) if s in subset])
        if len(ids):
            blocks.append(rng.choice(ids, size=(draws, len(ids))))
    sample = np.concatenate(blocks, axis=1)
    assert sample.shape == (draws, len(cohort))
    weights = np.zeros((draws, len(cohort)), int)
    np.add.at(weights, (np.arange(draws)[:, None], sample), 1)
    denom = weights @ n
    mask = denom > 0
    result["nonempty_draws"] = int(mask.sum())
    for j, outcome in enumerate(("conflict", "contact")):
        pos = totals[:, :, j, :] / 200
        val = np.concatenate((pos, pos[:, :, 1:].mean(2, keepdims=True)), axis=2)
        diff = val[:, 1] - val[:, 0]
        boots = (weights[mask] @ diff) / denom[mask, None]
        effect = diff.sum(0) / n.sum()
        street_effects = diff[n > 0] / n[n > 0, None]
        result[outcome] = dict(
            mean=(val.sum(0) / n.sum()).tolist(),
            change=effect.tolist(),
            interval=np.percentile(boots, [2.5, 97.5], axis=0).T.tolist(),
            median=np.median(street_effects, axis=0).tolist(),
            lower=(street_effects < -1e-12).sum(0).tolist(),
            higher=(street_effects > 1e-12).sum(0).tolist(),
        )
    return result


def summarize(positions, policies=co.POLICIES, stages=tuple(STAGES), draws=10000):
    to_index(positions)
    out = {}
    for policy in policies:
        runs = [q for q in positions if q["policy"] == policy]
        if "empty" in stages:
            for fog, mode in product(("S20", "LF20"), ("hold", "leave")):
                x = [q for q in runs if q["kind"] == "nl" and q["fog"] == fog]
                v = rates(x, co.EIGHT + co.PANDASET, mode, "orig", "g8", draws)
                if v["all"] != 19 or v["shared"] != 19:
                    raise ValueError("Expected 19 paired streets")
                out[f"{policy}/{fog}/{mode}"] = v
        if "approach" in stages:
            x = [q for q in runs if q["kind"] == "st"]
            for left, right in PAIR:
                v = rates(x, co.NUSCENES, "stop", left, right, draws)
                if v["all"] != 80:
                    raise ValueError("Expected 80 paired approaches")
                out[f"{policy}/{left}/{right}"] = v
    return out


def read():
    with gzip.open(RESULT, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--simulate", action="store_true")
    opt = cli.parse_args()
    raw = co.read()
    pos = read()
    if len(pos) != 476 * len(co.POLICIES):
        raise ValueError("The position file does not cover the full comparison")
    for m, p in product(co.POLICIES, STAGES):
        sub = [x for x in pos if x["policy"] == m and x["kind"] == ("st" if p == "approach" else "nl")]
        check_counts(raw, sub, m, p)
        if opt.simulate:
            assert to_index(process(select(raw, m, p))) == to_index(sub)
    print(json.dumps(summarize(pos), allow_nan=False, indent=2))
