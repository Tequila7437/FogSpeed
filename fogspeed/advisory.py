"""Replay matched speed advice for ten following vehicles.

Run python -m fogspeed.advisory to recalculate outcomes or append --simulate
to rerun every platoon. The first receiving vehicle is directly behind the
policy. A change in desired speed leaves its present speed and gap intact.
"""

import argparse
import gzip
from itertools import product
import json

import numpy as np

from . import cohort as co
from . import exposure
from . import following as ff
from . import matched
from . import roads
from .approach import accepted, start
from .traffic import simulator

ARMS = ("g8", "late2")
VISIBILITY = (10, 20, 40)
MODES = ("none", "first", "matched", "independent", "slowest")
RESULT = co.RESULTS / "advisory.jsonl.gz"


def desired(fp, speed, first=False):
    """Lower the desired free-flow speed only for recipients."""
    current = fp["v0"]
    if current.shape != (200, 10) or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Expected a positive target and 200 platoons of ten")
    target = current.copy()
    count = 1 if first else 10
    target[:, :count] = np.minimum(current[:, :count], speed)
    return dict(fp, v0=target)


def run(row, advice, first=False):
    sim = simulator()
    visibility = int(row["fog"].lstrip("SLF"))
    if advice not in VISIBILITY or first and advice != visibility:
        raise ValueError("Unexpected speed assignment")
    params, law, x, v = start(visibility)
    fp = desired(params, sim.C.v_safe_human(advice), first)
    speeds = [*row["v"], row["final_speed"]]
    if speeds[-1] > 0:
        speeds.append(0.0)
    lead = sim.S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    result = sim.D.simulate(lead, fp, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
    if sim.D.init_state_mismatch(result["init_aware"], x, lead, fp["rvis"], law["L"]):
        raise ValueError("First visibility check failed")
    return ff.collapse(result)


def process(data, reference, model):
    rows = ff.select(data, model, "approach")
    ff.check_counts(data, reference, model, "approach")
    original = ff.to_index(reference)
    for r in rows:
        if r["arm"] not in ARMS:
            continue
        item = {field: r[field] for field in ff.FIELDS}
        item["none"] = original[tuple(r[k] for k in ff.FIELDS)]["stop"]
        if accepted(r):
            item["first"] = run(r, int(r["fog"].lstrip("SLF")), True)
            for v in VISIBILITY:
                item[str(v)] = run(r, v)
        yield item


def vector(state):
    """Counts of ten-vehicle successes, conflicts at each link and contacts."""
    a = np.array([state["all_free"], *state["conflict"], *state["contact"]])
    if a.shape != (21,) or not np.issubdtype(a.dtype, np.integer) or np.any((a < 0) | (a > 200)):
        raise ValueError("Invalid traffic counts")
    if (a[1:11] + a[0] > 200).any() or (a[1:11] < a[11:]).any() or a[1:11].sum() + a[0] < 200:
        raise ValueError("Inconsistent platoon and link counts")
    return a


def counts(row):
    """All cases contribute to joint success. Other rates condition on a valid stop."""
    if row["none"] is None:
        if any(k in row for k in ("first", "10", "20", "40")):
            raise ValueError("No follow-up of a failed stop")
        return np.zeros((len(MODES), 21))
    weather = row["fog"].lstrip("SLF")
    low, medium, high = [vector(row[str(v)]) for v in VISIBILITY]
    independent = (low + 2 * medium + high) / 4
    return np.stack([vector(row["none"]), vector(row["first"]), vector(row[weather]), independent, low])


def totals(rows):
    values = sum((counts(r) for r in rows), start=np.zeros((len(MODES), 21)))
    n = sum(r["none"] is not None for r in rows)
    out = dict(approaches=len(rows), stops=n)
    for name, a in zip(MODES, values):
        out[name] = dict(
            all_free=a[0] / (200 * len(rows)),
            first_free=(n * 200 - a[1]) / (200 * len(rows)),
            conflict=(a[1:11] / (n * 200)).tolist() if n else None,
            contact=(a[11:] / (n * 200)).tolist() if n else None,
        )
    return out


def flip(by_street, rule):
    """Flip each independent cluster and keep equal clip weights."""
    groups = roads.units(tuple(by_street), rule)[0]
    weights = np.array([sum(by_street[s] for s in g) for g in groups])
    if not groups or not np.isfinite(weights).all():
        raise ValueError("Invalid group differences")
    draws = np.array(list(product((-1, 1), repeat=len(groups)))) @ weights
    return float(np.mean(np.abs(draws) >= abs(weights.sum()) - 1e-12))


def summary(rows, draws=10000):
    keys = {(s, f, z, a) for s, f, z, a in product(co.NUSCENES, co.STOP, "HJ", ARMS)}
    found = {(r["street"], r["fog"], r["seed"], r["arm"]) for r in rows}
    if len(rows) != len(keys) or keys != found or len({r["policy"] for r in rows}) != 1:
        raise ValueError("Expected 160 distinct approaches for one policy")
    result = {}
    for arm in ARMS:
        block = [r for r in rows if r["arm"] == arm]
        scores = totals(block)
        scores["visibility"] = {
            str(v): totals([r for r in block if int(r["fog"].lstrip("SLF")) == v]) for v in VISIBILITY
        }
        per_street = [[r for r in block if r["street"] == s] for s in co.NUSCENES]
        cube = np.array([sum(counts(r) for r in sample) for sample in per_street])
        denominator = 200 * np.array(
            [sum(r["none"] is not None for r in sample) for sample in per_street]
        )
        for left, right in (
            ("none", "first"),
            ("first", "matched"),
            ("independent", "matched"),
            ("slowest", "matched"),
        ):
            a, b = MODES.index(left), MODES.index(right)
            effects = dict(zip(co.NUSCENES, (cube[:, b, 0] - cube[:, a, 0]) / 1600))
            outcomes = {}
            for rule in ("scene", "log"):
                study = roads.sensitivity(effects, rule, draws)
                study["permutation"] = flip(effects, rule)
                for j in (1, 2):
                    study["follower" + str(j)] = exposure.pairs_ci(
                        denominator, cube[:, a, j], cube[:, b, j], co.NUSCENES, rule, draws
                    )
                outcomes[rule] = study
            scores[left + "_to_" + right] = outcomes
        result[arm] = scores
    return result


def report(rows, models=co.POLICIES, draws=10000):
    if len(rows) != len(models) * 160:
        raise ValueError("Missing recorded conditions")
    out = {m: summary([x for x in rows if x["policy"] == m], draws) for m in models}
    family = {m: s["g8"]["independent_to_matched"]["log"] for m, s in out.items()}
    adjusted = matched.holm({m: s["permutation"] for m, s in family.items()})
    for m in family:
        family[m]["adjusted"] = adjusted[m]
    return out


def read():
    with gzip.open(RESULT, "rt", encoding="utf-8") as src:
        return [json.loads(x) for x in src]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    stored = read()
    if ap.parse_args().simulate:
        data, ref = co.read(), ff.read()
        actual = [
            r
            for m in co.POLICIES
            for r in process(data, [x for x in ref if x["policy"] == m and x["kind"] == "st"], m)
        ]
        if ff.to_index(stored) != ff.to_index(actual):
            raise ValueError("Traffic outcomes disagree")
    print(json.dumps(report(stored), allow_nan=False, indent=2))
