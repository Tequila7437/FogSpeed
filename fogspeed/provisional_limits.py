"""Do following drivers need visibility information before a vehicle report?

Run python3 -m fogspeed.provisional_limits to compare the recorded outcomes.
Add --simulate to replay the 15 choices for the initial desired speed.
"""

import argparse
import importlib.util
from types import SimpleNamespace
import gzip
import json
from itertools import product
import numpy as np

from . import alert, early_estimate as early, travel_bounds as tb

fixed, limits, transfer = tb.fixed, tb.lm, tb.transfer
FILE = limits.co.RESULTS / "provisional_limits.jsonl.gz"
DATASETS = ("nuScenes", "PandaSet")
GROUPS = ("realtime", "transfer")
SEED = 2026123001
INITIAL = (*fixed.OPTIONS, "wait")
SWITCH = tuple("change_" + q for q in fixed.OPTIONS)
CANDIDATES = (*SWITCH, "wait", *fixed.OPTIONS)
N = 200


def runs(source, model, data):
    group = GROUPS[DATASETS.index(source)]
    return early.trials(group, data, model, [])


def simulate(source, r):
    """Only the desired speed changes at the first report. Drivers retain their state."""
    row = {k: r[k] for k in (*transfer.KEY, "report")}
    row["source"] = source
    if not limits.co.accepted(r):
        return row
    v = int(r["fog"][-2:])
    fp, law, x, u = limits.law.initial(source, v, "standard")
    path = limits.law.lead_path(r)
    later = limits.speeds(fp, v, "ten")["v0"]
    rule = limits.speeds if source == DATASETS[0] else transfer.parameters
    switch = alert.step("report_time", r["report"])
    sim = limits.law.simulator()
    spec = importlib.util.spec_from_file_location("switch_response", sim.D.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    if engine.S is not sim.S or engine.C is not sim.C:
        raise ValueError("Unexpected traffic simulator")
    for name in INITIAL:
        args = fp if name == "wait" else rule(fp, v, name)
        for speed in (args["v0"], later):
            if speed.shape != (200, 10) or not np.all((speed > 0) & (speed <= fp["v0"] + 1.0e-12)):
                raise ValueError("Speed outside the driver's range")
        update = early.Update(sim.S, switch, args["v0"], later)
        engine.S = SimpleNamespace(a_free=update.a_free, a_idm=update.a_idm)
        result = engine.simulate(
            path, fp, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=200
        )
        if engine.init_state_mismatch(result["init_aware"], x, path, fp["rvis"], law["L"]):
            raise ValueError("Initial visibility changed")
        history = result["traj"]
        if len(history) != 2400 or update.tick != 2400 or update.pending is not None:
            raise ValueError("Incomplete replay")
        hit = result["collided"].any(axis=1)
        if not np.array_equal(hit, np.isfinite(result["t_crash"]).any(axis=1)):
            raise ValueError("First contact absent")
        row[name] = dict(
            strike=limits.bt.encode(hit),
            four=float((history[79][1] - x).mean()),
            meters=(history[159][1] - x).mean(axis=1).tolist(),
        )
        del history, result
    return row


def archived(source):
    frozen = limits.read() if source == DATASETS[0] else transfer.read()

    def lookup(values):
        matched = {transfer.key(r): r for r in values if r["law"] == "standard"}
        if len(matched) != (320 if source == DATASETS[0] else 220):
            raise ValueError("Incomplete comparison records")
        return matched

    delayed = {early.case(r): r for r in early.read() if r["group"] == GROUPS[DATASETS.index(source)]}
    if len(delayed) * 2 != len(frozen):
        raise ValueError("Incomplete late advice records")
    return (lookup(frozen), lookup([q for q in tb.read() if q["source"] == source]), delayed)


def validate(q, r, ref):
    info = (*transfer.KEY, "report")
    if any(q[k] != r[k] for k in info):
        raise ValueError("Unpaired approaches")
    base, short, wait = ref[0][transfer.key(r)], ref[1][transfer.key(r)], ref[2][early.case(r)]
    if not limits.co.accepted(r):
        if "ten" in base or "ten" in short or "wait" in wait or set(q) != {*info, "source"}:
            raise ValueError("Unsuccessful stop in contact analysis")
        return
    if set(q) != {*info, "source", *INITIAL}:
        raise ValueError("Missing or extra rule")
    for k in INITIAL:
        z = q[k]
        meters = np.asarray(z["meters"])
        if (
            set(z) != {"meters", "four", "strike"}
            or meters.shape != (N,)
            or not (0 < z["four"] <= meters.mean() < 100)
            or not np.isfinite(meters).all()
        ):
            raise ValueError("Invalid progress")
        limits.bt.decode(z["strike"])
        if k == "wait":
            if z["strike"] != wait[k]["hit"] or abs(meters.mean() - wait[k]["meters"]) > 1.0e-8:
                raise ValueError("The delayed control changed")
        else:
            same = k == r["fog"][-2:] or r["report"] is None
            if same and z["strike"] != base[k]["strike"]:
                raise ValueError("Unchanged speed rule with a new contact")
            if same or r["report"] >= 40:
                np.testing.assert_allclose(z["four"], short[k]["4"]["mean"], rtol=0, atol=1.0e-8)
            if same or r["report"] >= 80:
                np.testing.assert_allclose(meters, base[k]["meters"], rtol=0, atol=1.0e-8)


def sample(q, ref):
    """Return driver means at eight seconds, success indicators and four-second travel."""
    if "wait" not in q:
        return None
    k = transfer.key(q)
    original, short = ref[0][k], ref[1][k]
    rows = [q[t] for t in INITIAL]
    values = rows + [original[t] for t in fixed.METHODS]
    travel = np.array([z["meters"] for z in values])
    success = np.array([~limits.bt.decode(z["strike"]) for z in values])
    dist = [z["four"] for z in rows] + [short[t]["4"]["mean"] for t in fixed.METHODS]
    if travel.shape != success.shape or travel.shape != (len(CANDIDATES) + 1, N):
        raise ValueError("Incomplete paired estimates")
    return np.stack((travel.T, success.T), axis=2), np.array(dist)


def optimum(point, draws, names, x):
    reference = point[-1]
    y = 1 - x
    best, i, j, w = fixed.best(
        point[None, : len(names), x], point[None, : len(names), y], point[None, -1, x]
    )
    if not np.isfinite(best[0]):
        return None
    weights = np.zeros(len(names))
    weights[i[0]] += 1.0 - w[0]
    weights[j[0]] += w[0]
    z = weights @ point[: len(names)]
    if (
        z[x] < reference[x] - 1.0e-9
        or abs(z[y] - best[0]) > 1.0e-9
        or np.min(weights) < 0
        or abs(weights.sum() - 1.0) > 1.0e-9
    ):
        raise ArithmeticError("Infeasible mixture")
    out = dict(
        meters=float(z[0]),
        success_percent=float(z[1]),
        difference=float(reference[y] - z[y]),
        weights={k: float(p) for k, p in zip(names, weights) if p > 0},
    )
    if draws is not None:
        score = fixed.best(draws[:, : len(names), x], draws[:, : len(names), y], draws[:, -1, x])[0]
        out["infeasible"] = int((~np.isfinite(score)).sum())
        if out["infeasible"] == 0:
            out["interval"] = np.percentile(draws[:, -1, y] - score, [2.5, 97.5]).tolist()
    return out


def contrast(items, resample=False):
    blocks = (
        fixed.roads.units(limits.co.NUSCENES, "log")[0]
        if resample
        else [set(r["street"] for r, z in items)]
    )
    index = {k: i for i, g in enumerate(blocks) for k in g}
    totals = np.zeros((len(blocks), N, len(CANDIDATES) + 1, 2))
    counts = np.zeros((len(blocks), 2), int)
    short = np.zeros(totals.shape[2])
    for row, z in items:
        g = index[row["street"]]
        counts[g, 1] += 1
        if z is None:
            continue
        totals[g] += z[0]
        short += z[1]
        counts[g, 0] += 1
    n, all_cases = counts.sum(axis=0).tolist()
    out = dict(pairs=N * all_cases, replays=N * n)
    if not n:
        return out
    point = totals.sum(axis=(0, 1)) / (N * np.array([n, all_cases]))
    point[:, 1] *= 100.0
    four = np.column_stack((short / n, point[:, 1]))
    out["values"] = {
        k: dict(
            meters=float(x),
            successes=int(round(y * out["pairs"] / 100.0)),
            success_percent=float(y),
            four=float(d),
        )
        for k, (x, y), d in zip((*CANDIDATES, "ten"), point, short / n)
    }
    draws = None
    if resample:
        rng = np.random.default_rng(SEED)
        m = len(blocks)
        roads = rng.multinomial(m, [1 / m] * m, size=10000)
        teams = rng.multinomial(N, [1 / N] * N, size=10000)
        draws = fixed.estimates(totals, counts, roads, teams)
        if len(draws) != 10000:
            raise ValueError("Empty resample")
    out["all"] = optimum(point, draws, CANDIDATES, 0)
    out["update"] = optimum(point, None, SWITCH, 0)
    out["at_success"] = optimum(point, draws, CANDIDATES, 1)
    out["at_four"] = optimum(four, None, CANDIDATES, 0)
    return out


def report(data, simulate_all=False):
    originals = limits.co.read()
    out = {}
    if len(data) != 540:
        raise ValueError("Expected 320 and 220 approaches")
    for source in DATASETS:
        ref = archived(source)
        selected = [r for r in data if r["source"] == source]
        lookup = {transfer.key(r): r for m in limits.co.POLICIES for r in runs(source, m, originals)}
        if len(selected) != len(lookup) or set(map(transfer.key, selected)) != set(lookup):
            raise ValueError("Incomplete or repeated approaches")
        measurements = []
        for q in selected:
            r = lookup[transfer.key(q)]
            validate(q, r, ref)
            if simulate_all:
                repeat = simulate(source, r)
                for k in INITIAL:
                    if k in repeat:
                        left, right = q[k], repeat[k]
                        if left["strike"] != right["strike"]:
                            raise ValueError("Contact mismatch")
                        np.testing.assert_allclose(
                            [left["four"], *left["meters"]],
                            [right["four"], *right["meters"]],
                            rtol=0,
                            atol=1.0e-8,
                        )
            measurements.append((q, sample(q, ref)))
        group = {
            m: contrast([(r, z) for r, z in measurements if r["policy"] == m]) for m in limits.co.POLICIES
        }
        group["pooled"] = contrast(measurements, source == DATASETS[0])
        if source == DATASETS[1]:
            for j, cluster in enumerate(fixed.roads.SESSIONS, 1):
                group["session_" + str(j)] = contrast(
                    [(r, z) for r, z in measurements if r["street"] in cluster]
                )
        out[source] = group
    return out


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(r) for r in f]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), p.parse_args().simulate), indent=2, allow_nan=False))
