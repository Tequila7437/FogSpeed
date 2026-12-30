"""Replay a stop with different limits on the following drivers' perception.

Use python -m fogspeed.exposure, adding --simulate for a fresh simulation.
Drivers use the same vehicle dynamics, desired speeds and braking limits.
"""

import argparse
from collections import defaultdict
import gzip
from itertools import product
import json

import numpy as np

from . import cohort as co
from . import following as ff
from . import roads
from .approach import start, accepted
from .traffic import simulator


ARMS = ("orig", "g8", "late2")
MODES = ("baseline", "immediate", "continuous", "unsettled")
RESULT = co.RESULTS / "exposure.jsonl.gz"


def alter(fp, idm, pos, speed, mode):
    """Change only how followers acquire the vehicle ahead, or omit the warm-up."""
    if mode not in MODES:
        raise ValueError(mode)
    opts = fp.copy()
    if mode in {"immediate", "continuous"}:
        opts["tau"] = np.zeros_like(fp["tau"])
    if mode == "continuous":
        opts["rvis"] = np.full_like(fp["rvis"], np.inf)
    if mode == "unsettled":
        gap = idm["s0"] + fp["v0"] * idm["T"]
        pos = -np.cumsum(gap + idm["L"], axis=1)
        speed = fp["v0"]
    return opts, pos.copy(), speed.copy()


def simulate(row, mode):
    sim = simulator()
    visibility = int(row["fog"].lstrip("SLF"))
    fp, idm, pos, speed = start(visibility)
    fp, pos, speed = alter(fp, idm, pos, speed, mode)
    velocities = [*row["v"], row["final_speed"]]
    if velocities[-1] > 0:
        velocities.append(0.0)
    t = np.arange(len(velocities)) * 0.1
    track = sim.S.leader_track(t, velocities)
    state = sim.D.simulate(track, fp, idm=idm, x_init=pos, v_init=speed, model="idm")
    if sim.D.init_state_mismatch(state["init_aware"], pos, track, fp["rvis"], idm["L"]):
        raise ValueError("Follower gap does not match visibility flag")
    return ff.collapse(state)


def process(data, reference, policy):
    rows = ff.select(data, policy, "approach")
    ff.check_counts(data, reference, policy, "approach")
    index = ff.to_index(reference)
    for row in rows:
        if row["arm"] not in ARMS:
            continue
        item = {k: row[k] for k in ff.FIELDS}
        item["baseline"] = index[tuple(row[k] for k in ff.FIELDS)]["stop"]
        for mode in MODES[1:]:
            item[mode] = simulate(row, mode) if accepted(row) else None
        yield item


def group_values(group, mode, ids):
    """Per-clip counts. Retain all approaches for the joint endpoint."""
    pairs = defaultdict(dict)
    for r in group:
        key = r["street"], r["fog"], r["seed"]
        arm = r["arm"]
        if arm in pairs[key] or arm not in ARMS or key[0] not in ids:
            raise ValueError("Bad pair key")
        pairs[key][arm] = r[mode]
    total = np.zeros(len(ids), int)
    success = np.zeros((len(ids), len(ARMS)), int)
    shared = np.zeros_like(total)
    hits = np.zeros((len(ids), 2, 3), int)
    for (scene, _, _), arms in pairs.items():
        if set(arms) != set(ARMS):
            raise ValueError("Missing arm")
        i = ids.index(scene)
        total[i] += 1
        for j, name in enumerate(ARMS):
            x = arms[name]
            if x is not None:
                success[i, j] += 200 - x["conflict"][0]
        a, b = arms["g8"], arms["late2"]
        if a is None or b is None:
            continue
        shared[i] += 1
        for j, x in enumerate([a, b]):
            hits[i, j] += [x["conflict"][0], x["contact"][0], sum(x["conflict"][1:])]
    return total, success, shared, hits


def pairs_ci(counts, left, right, ids, rule, draws=10000):
    """Paired change in a ratio. Draw whole clusters and preserve the denominators."""
    if sum(counts) == 0:
        return None
    w, groups = roads.draw_sums(ids, rule, draws)
    delta = right - left
    d = w @ counts
    z = d > 0
    sample = ((w @ delta)[z]) / d[z]
    omit = []
    change = []
    for g in groups:
        use = np.array([s in g for s in ids])
        if counts[use].sum():
            change.append(float(delta[use].sum() / counts[use].sum()))
        if counts[~use].sum():
            omit.append(float(delta[~use].sum() / counts[~use].sum()))
    return dict(
        n=int(sum(counts)),
        clusters=len(change),
        left=float(sum(left) / sum(counts)),
        right=float(sum(right) / sum(counts)),
        ci=np.percentile(sample, [2.5, 97.5]).tolist(),
        change=float(sum(delta) / sum(counts)),
        draws=int(z.sum()),
        omit=omit,
        up=sum(x > 0 for x in change),
        down=sum(x < 0 for x in change),
        median=float(np.median(change)),
    )


def summary(group, draws=10000):
    expected = set(product(co.NUSCENES, ("S10", "S20", "LF20", "LF40"), ("H", "J"), ARMS))
    found = {(r["street"], r["fog"], r["seed"], r["arm"]) for r in group}
    if found != expected or len(group) != len(found) or len({r["policy"] for r in group}) != 1:
        raise ValueError("Expected all approaches of one policy")
    for r in group:
        for mode in MODES:
            x = r[mode]
            if (x is None) != (r["baseline"] is None):
                raise ValueError("Follower treatment changed stop eligibility")
            if x is not None:
                hit = np.asarray(x["conflict"])
                contact = np.asarray(x["contact"])
                if (
                    hit.shape != (10,)
                    or contact.shape != (10,)
                    or not ((contact >= 0) & (contact <= hit) & (hit <= 200)).all()
                ):
                    raise ValueError("Incorrect counts")
                if not max(0, 200 - hit.sum()) <= x["all_free"] <= 200 - hit.max():
                    raise ValueError("Impossible platoon count")
    out = {}
    ids = list(co.NUSCENES)
    for mode in MODES:
        total, joint, shared, hits = group_values(group, mode, ids)
        if not (total == 8).all():
            raise ValueError("Unbalanced approach counts")
        values = dict(shared=int(shared.sum()), joint=joint.sum(0).tolist())
        for rule in ("scene", "log"):

            def compare(den, a, b):
                return pairs_ci(den, a, b, ids, rule, draws)

            values[rule] = dict(
                benefit=compare(total * 200, joint[:, 0], joint[:, 1]),
                delay=compare(total * 200, joint[:, 1], joint[:, 2]),
                conflict=compare(shared * 200, hits[:, 0, 0], hits[:, 1, 0]),
                contact=compare(shared * 200, hits[:, 0, 1], hits[:, 1, 1]),
                others=compare(shared * 1800, hits[:, 0, 2], hits[:, 1, 2]),
            )
        out[mode] = values
    return out


def read():
    with gzip.open(RESULT) as f:
        return [json.loads(s) for s in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    rows = read()
    if args.simulate:
        data, ref = co.read(), ff.read()
        actual = [
            e
            for m in co.POLICIES
            for e in process(data, [v for v in ref if v["kind"] == "st" and v["policy"] == m], m)
        ]
        if ff.to_index(rows) != ff.to_index(actual):
            raise ValueError("Replayed counts disagree")
    print(json.dumps({m: summary([e for e in rows if e["policy"] == m]) for m in co.POLICIES}, indent=2))
