"""Compare when to advise a platoon using only calibrated fog.

Run python -m fogspeed.calibrated_advice for the three visibility levels,
or add --simulate to replay the recorded approaches. All arms share the
same lead trajectory and the same 200 platoons of ten drivers.
"""

import argparse
import gzip
import importlib.util
from itertools import product
import json
import math
from types import SimpleNamespace

import numpy as np

from . import early_estimate as early, onsets, provisional_limits as provisional
from . import report_signal as signal

co = early.cohort
FILE = co.RESULTS / "calibrated_advice.jsonl.gz"
FOG = ("LF10", "LF20", "LF40")
ARMS = ("wait", "start", "constant", "update", "preset")
N = 200
SEED = 2026123005
key = early.case


def records():
    source, extra = co.read(), early.dense.read()
    result = []
    for model in co.POLICIES:
        for section in ("realtime", "dense"):
            for r in early.trials(section, source, model, extra):
                if r["fog"] in FOG:
                    result.append(r)
    expected = set(product(co.POLICIES, co.NUSCENES, FOG, "HJ"))
    if len(result) != 240 or {key(r)[:-1] for r in result} != expected:
        raise ValueError("Expected all four policies on ten streets, three fog levels and two seeds")
    return result


def settings(fp, vis):
    def advised(v):
        return np.minimum(fp["v0"], early.budget.limit(v, 10))

    matched, middle, lowest = advised(vis), advised(20), advised(10)
    return {
        "wait": (fp["v0"], matched),
        "start": (matched, matched),
        "constant": (middle, middle),
        "update": (middle, matched),
        "preset": (middle, lowest),
    }


def replay(r):
    q = {k: r[k] for k in early.FIELDS}
    if (r["kind"], r["phase"], r["arm"]) != ("st", "delay", "tight") or r["fog"] not in FOG:
        raise ValueError("Unexpected approach")
    if not co.accepted(r):
        return q
    if r["report"] is not None and not 0 <= r["report"] < len(r["v"]):
        raise ValueError("Report outside the approach")
    vis = int(r["fog"][-2:])
    fp, law, x, u = early.budget.population("nuScenes", vis)
    position = early.bias.path(r)
    switch = early.alert.step("report_time", r["report"])
    sim = early.budget.simulator()
    spec = importlib.util.spec_from_file_location("replay_calibrated", sim.D.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    if engine.S is not sim.S or engine.C is not sim.C or x.shape != (N, 10) or x.shape != u.shape:
        raise ValueError("Unexpected reference model or initial conditions")
    for name, (first, later) in settings(fp, vis).items():
        if not all(a.shape == x.shape and np.all((0 < a) & (a <= fp["v0"])) for a in (first, later)):
            raise ValueError("Invalid speed limits")
        change = early.Update(sim.S, switch, first, later)
        engine.S = SimpleNamespace(a_free=change.a_free, a_idm=change.a_idm)
        result = engine.simulate(
            position, fp, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=N
        )
        if engine.init_state_mismatch(result["init_aware"], x, position, fp["rvis"], law["L"]):
            raise ValueError("Initial visibility mismatch")
        if len(result["traj"]) != 2400 or change.tick != 2400 or change.pending is not None:
            raise ValueError("Incomplete 120 s replay")
        hit = result["collided"].any(axis=1)
        if not np.array_equal(hit, np.isfinite(result["t_crash"]).any(axis=1)):
            raise ValueError("Missing contact time")
        t, pos = result["traj"][159][:2]
        if abs(t - 8.0) > 1.0e-10 or pos.shape != x.shape:
            raise ValueError("Missing travel sample")
        q[name] = dict(hit=early.encode(hit), meters=float((pos - x).mean()))
        del result
    return q


def archive():
    base = {key(r): r for r in onsets.read() if r["batch"] == 0 and r["group"] in ("realtime", "dense")}
    ref = {
        tuple(r[k] for k in early.FIELDS[:-1]): r
        for r in provisional.limits.read()
        if r["law"] == "standard"
    }
    update = {key(r): r for r in provisional.read() if r["source"] == "nuScenes"}
    preset = {key(r): r for r in signal.read() if r["source"] == "nuScenes" and r["after"] == "10"}
    if list(map(len, (base, ref, update, preset))) != [400, 320, 320, 320]:
        raise ValueError("Incomplete reference data")
    return base, ref, update, preset


def check(q, r, cached):
    if key(q) != key(r):
        raise ValueError("Mismatched trajectory or first report")
    success = co.accepted(r)
    base = cached[0][key(q)]
    if set(q) != set(early.FIELDS) | (set(ARMS) if success else set()) or success != ("start" in base):
        raise ValueError("Incorrect stop eligibility or missing comparison")
    if not success:
        return
    for arm in ARMS:
        z = q[arm]
        early.decode(z["hit"])
        if set(z) != {"hit", "meters"} or not 0 < z["meters"] < 100:
            raise ValueError("Invalid outcome")
        if arm in ("wait", "start"):
            b = base["report_time" if arm == "wait" else "start"]
            if z["hit"] != b["hit"] or abs(z["meters"] - b["8"]) > 1.0e-8:
                raise ValueError("Disagreement with the recorded advice times")
        elif r["fog"] != "LF10":
            idx = {"constant": 1, "update": 2, "preset": 3}[arm]
            b = cached[idx][key(q)[:-1] if idx == 1 else key(q)]["20"]
            if z["hit"] != b["strike"] or abs(z["meters"] - np.mean(b["meters"])) > 1.0e-8:
                raise ValueError("Disagreement with the recorded initial limit")
    if (
        q["fog"] == "LF10"
        and q["preset"] != q["update"]
        or q["fog"] == "LF20"
        and not q["constant"] == q["update"] == q["start"]
    ):
        raise ValueError("Equal speed commands produced different outcomes")


def totals(rows):
    stops = [r for r in rows if "start" in r]
    total = N * len(rows)
    done = N * len(stops)
    out = dict(pairs=total, replays=done, approaches=len(rows), stops=len(stops))
    for a in ARMS:
        hits = sum(int(r[a]["hit"], 16).bit_count() for r in stops)
        out[a] = dict(
            contacts=hits,
            successes=done - hits,
            meters=float(np.mean([q[a]["meters"] for q in stops])) if stops else None,
        )
    return out


def comparisons(rows):
    """Pair all starts. Resample road groups and entire platoons separately."""
    groups = early.roads.units(co.NUSCENES, "log")[0]
    index = {s: i for i, g in enumerate(groups) for s in g}
    weights = np.zeros(len(groups), dtype=int)
    controls = ("wait", "update")
    diff = np.zeros((len(controls), len(groups), N), dtype=int)
    switches = np.zeros((len(controls), 2), dtype=int)
    for q in rows:
        i = index[q["street"]]
        weights[i] += 1
        if "start" not in q:
            continue
        start = early.decode(q["start"]["hit"]).astype(int)
        for k, arm in enumerate(controls):
            delta = early.decode(q[arm]["hit"]).astype(int) - start
            diff[k, i] += delta
            switches[k] += [(delta > 0).sum(), (delta < 0).sum()]
    if len(groups) != 6 or np.any(weights == 0) or weights.sum() != 240:
        raise ValueError("Missing groups")
    rng = np.random.default_rng(SEED)
    roads = rng.multinomial(6, [1 / 6] * 6, size=10000)
    followers = rng.multinomial(N, [1 / N] * N, size=10000)
    out = {}
    for k, arm in enumerate(controls):
        sample = 100 * ((roads @ diff[k]) * followers).sum(axis=1) / (N * (roads @ weights))
        out[arm] = dict(
            gain=int(switches[k, 0]),
            loss=int(switches[k, 1]),
            points=float(100 * diff[k].sum() / (N * weights.sum())),
            interval=np.percentile(sample, [2.5, 97.5]).tolist(),
        )
    return out


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(line) for line in stream]


def check_replay(record, new):
    """Event bits must match exactly. Travel means can differ by a few floating-point units."""
    if set(record) != set(new) or key(record) != key(new):
        raise ValueError("Unmatched stop, report or trajectory")
    for a in ARMS:
        if a not in record:
            continue
        first, second = record[a], new[a]
        if set(first) != {"hit", "meters"} or set(second) != set(first) or first["hit"] != second["hit"]:
            raise ValueError(f"Contact outcomes differ in {key(record)} for {a}")
        x, y = first["meters"], second["meters"]
        tolerance = min(1.0e-8, 32 * math.ulp(max(1.0, abs(x))))
        if not (math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tolerance):
            raise ValueError(f"Travel differs in {key(record)} for {a}: {x} vs {y}")


def report(rows, simulate=False):
    ref, drivers = archive(), {key(r): r for r in records()}
    if len(rows) != len(drivers) or set(map(key, rows)) != set(drivers):
        raise ValueError("Missing or duplicate records")
    for q in rows:
        check(q, drivers[key(q)], ref)
        if simulate:
            check_replay(q, replay(drivers[key(q)]))
    out = {"all": totals(rows), "start_minus_control": comparisons(rows)}
    for field, levels in (("fog", FOG), ("policy", co.POLICIES)):
        out[field] = {v: totals([q for q in rows if q[field] == v]) for v in levels}
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), cli.parse_args().simulate), indent=2, allow_nan=False))
