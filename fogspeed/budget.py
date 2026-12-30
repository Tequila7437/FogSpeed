"""Choose a desired speed for an uncertain sight distance and reaction time.

The probability bound concerns one idealized stop per follower. The platoons
use the original car-following dynamics. Run python -m fogspeed.budget for
paired statistics, or append --simulate to rerun the trajectories.
"""

import argparse
from functools import lru_cache
import gzip
from itertools import product
import json
import math
import numpy as np
from . import advisory as ad
from . import cohort as co
from . import following as ff
from . import matched
from . import roads
from .approach import start, accepted
from .traffic import simulator

RESULT = co.RESULTS / "budget.jsonl.gz"
SEEDS = (2026122904, 2026122914)
LEVELS = ("reference", "single", "platoon", "shuffled", "slowest")
FOG = {"nuScenes": co.STOP, "PandaSet": co.FOG}
STREETS = {"nuScenes": co.NUSCENES, "PandaSet": co.PANDASET}


@lru_cache(None)
def distribution(visibility):
    params = simulator().C
    if not math.isfinite(visibility) or visibility <= 0:
        raise ValueError("A positive visibility is required")
    z, w = np.polynomial.legendre.leggauss(96)
    z *= params.Z_TRUNC
    w *= np.exp(-z * z / 2)
    d = (params.KAPPA_HUMAN + params.KAPPA_HUMAN_SD * z) * params.mor(visibility)
    return d, w / w.sum()


@lru_cache(None)
def _parameters():
    return simulator().C


def conditional(speed, distance):
    """Tail of the reaction time distribution after allowing for braking."""
    params = _parameters()
    if not math.isfinite(speed) or speed < 0 or not math.isfinite(distance) or distance <= 0:
        raise ValueError("Check sight distance and speed")
    if speed == 0:
        return 0.0
    time = distance / speed - speed / (2 * params.A_SSD)
    if time <= 0:
        return 1.0
    z = (math.log(time) - params.TAU_LN_MU) / params.TAU_LN_SIG
    return math.erfc(z / math.sqrt(2)) * 0.5


def shortfall(speed, visibility):
    d, w = distribution(visibility)
    return float(w @ [conditional(speed, float(r)) for r in d])


@lru_cache(None)
def limit(visibility, count):
    """Split a probability of 0.05 over one or ten stopping-distance events."""
    if count not in (1, 10):
        raise ValueError("Choose one follower or all ten")
    lo, hi = 0.0, 10.0
    for _ in range(52):
        speed = (lo + hi) / 2
        if shortfall(speed, visibility) > 0.05 / count:
            hi = speed
        else:
            lo = speed
    return lo


@lru_cache(None)
def population(source, v):
    if source == "nuScenes":
        return start(v)
    if source != "PandaSet":
        raise ValueError(source)
    sim = simulator()
    pop = sim.S.population(K=200, N=10, seed=SEEDS[0])
    headway = sim.D.sample_T(200, 10, seed=SEEDS[1])
    fp = sim.S.follower_params(pop, v, sim.D.CONFIGS_D["d_main"])
    law = dict(sim.C.IDM, T=headway)
    x, s, q = sim.D.warmup(fp, law, law["s0"] + law["T"] * fp["v0"], fp["v0"].copy())
    if q["n_warm_crash"] or q["n_warm_lead_crash"] or q["t_warm_run"] != 100:
        raise ValueError("Invalid initialization")
    return fp, law, x, s


def group(records, source, policy):
    phase = "cross" if source == "nuScenes" else "pcar"
    chosen = [r for r in records if r["phase"] == phase and r["policy"] == policy]
    co.check(chosen, [policy], [phase])
    cases = [r for r in chosen if r["arm"] == "g8" and r["kind"] == "st"]
    if len(cases) != (80 if source == "nuScenes" else 55):
        raise ValueError("Missing approaches")
    return cases


def speeds(v):
    return {
        "reference": simulator().C.v_safe_human(v),
        "single": limit(v, 1),
        **{str(w): limit(w, 10) for w in ad.VISIBILITY},
    }


def replay(row, source, cap):
    sim = simulator()
    vis = int(row["fog"].lstrip("SLF"))
    fp, law, x, v = population(source, vis)
    user = ad.desired(fp, cap)
    velocity = [*row["v"], row["final_speed"]]
    if velocity[-1] > 0:
        velocity.append(0.0)
    path = sim.S.leader_track(np.arange(len(velocity)) * 0.1, velocity)
    data = sim.D.simulate(path, user, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
    result = ff.collapse(data)
    result["no_contact"] = int((~data["collided"].any(axis=1)).sum())
    return result


def process(records, source, policy):
    for row in group(records, source, policy):
        out = {k: row[k] for k in ff.FIELDS}
        out["source"] = source
        v = int(row["fog"].lstrip("SLF"))
        if accepted(row):
            out["profiles"] = {k: replay(row, source, val) for k, val in speeds(v).items()}
        yield out


def measurements(row):
    """Rows are speed rules. Columns are contact-free and conflict-free platoons,
    contacts, conflicts, qualifying stops and desired speed, respectively.
    """
    source = row["source"]
    v = int(row["fog"].lstrip("SLF"))
    desired = population(source, v)[0]["v0"]
    obs = row.get("profiles")
    q = {}
    for label, cap in speeds(v).items():
        a = np.zeros(6)
        a[5] = np.minimum(desired, cap).mean()
        if obs is not None:
            item = obs[label]
            hit, fail = item["no_contact"], item["all_free"]
            if not 0 <= fail <= hit <= 200:
                raise ValueError("Invalid contact or conflict count")
            a[:5] = [hit / 200, fail / 200, sum(item["contact"]) / 2000, sum(item["conflict"]) / 2000, 1]
        q[label] = a
    independent = np.mean([q[fog.lstrip("SLF")] for fog in FOG[source]], axis=0)
    return np.array([q["reference"], q["single"], q[str(v)], independent, q["10"]])


def average(rows):
    n = len(rows)
    x = np.array([measurements(r) for r in rows])
    total = x.sum(axis=0)
    stopped = int(total[0, 4])
    values = {
        k: dict(
            contact_free=q[0] / n,
            conflict_free=q[1] / n,
            contact=q[2] / stopped if stopped else None,
            conflict=q[3] / stopped if stopped else None,
            desired=q[5] / n,
        )
        for k, q in zip(LEVELS, total)
    }
    if abs(values["platoon"]["desired"] - values["shuffled"]["desired"]) > 1.0e-10:
        raise ValueError("Shuffling changed the mean desired speed")
    return dict(approaches=n, stops=stopped, **values)


def permutation(effects, rule):
    blocks = sum(roads.units(list(effects), rule), [])
    w = np.array([sum(effects[s] for s in block) for block in blocks])
    signs = np.array(list(product((-1, 1), repeat=len(blocks))))
    return float(np.mean(np.abs(signs @ w) >= abs(w.sum()) - 1.0e-12))


def summary(rows, source, draws=10000):
    manifest = {
        (s, f, z)
        for s in STREETS[source]
        for f in FOG[source]
        for z in ("HJ" if source == "nuScenes" else "K" if f.startswith("L") else "A")
    }
    if len(rows) != len(manifest) or {(r["street"], r["fog"], r["seed"]) for r in rows} != manifest:
        raise ValueError("Wrong conditions")
    if len({r["policy"] for r in rows}) != 1 or any(
        r["source"] != source or r["arm"] != "g8" or r["kind"] != "st" for r in rows
    ):
        raise ValueError("Unexpected policy or drive")
    s = average(rows)
    scenes = {scene: average([r for r in rows if r["street"] == scene]) for scene in STREETS[source]}
    for left in ("reference", "single", "shuffled", "slowest"):
        delta = {k: y["platoon"]["contact_free"] - y[left]["contact_free"] for k, y in scenes.items()}
        key = left + "_to_platoon"
        s[key] = {}
        for rule in ("scene", "log") if source == "nuScenes" else ("scene", "session"):
            scores = roads.sensitivity(delta, rule, draws)
            scores["permutation"] = permutation(delta, rule)
            s[key][rule] = scores
    return s


def report(rows, source, models=co.POLICIES, draws=10000):
    ranks = {
        m: summary([r for r in rows if r["source"] == source and r["policy"] == m], source, draws)
        for m in models
    }
    rule = "log" if source == "nuScenes" else "scene"
    family = {m: u["single_to_platoon"][rule] for m, u in ranks.items()}
    p = matched.holm({m: y["permutation"] for m, y in family.items()})
    for m, y in family.items():
        y["adjusted"] = p[m]
    return ranks


def read():
    with gzip.open(RESULT, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    opts = ap.parse_args()
    rows = read()
    if opts.simulate:
        data = co.read()
        fresh = [x for source in STREETS for policy in co.POLICIES for x in process(data, source, policy)]
        if ff.to_index(rows) != ff.to_index(fresh):
            raise ValueError("Replayed records changed")
    print(json.dumps({s: report(rows, s) for s in STREETS}, allow_nan=False, indent=2))
