"""Compare actual distance traveled by the same ten followers and the timing of contacts.

Use python -m fogspeed.travel to read the records. Add --simulate to repeat the replays.
"""

import argparse
import gzip
import json
import numpy as np
from . import braking_advice as ba, braking_traffic as bt
from . import cohort as co, following as ff, roads, shared_visibility as sv

FILE = co.RESULTS / "travel.jsonl.gz"
RULES = ("fixed", "ten")
SECONDS = (4, 8, 12)
VIS = (10, 20, 40)


def extract(state, x):
    """First contact in 0.05 s ticks, then distance per follower in each platoon."""
    t = state["t_crash"]
    if t.shape != (200, 10) or not np.array_equal(np.isfinite(t), state["collided"]):
        raise ValueError("Invalid timing data")
    first = np.min(np.where(np.isfinite(t), t, np.inf), axis=1)
    ticks = np.rint(np.where(np.isfinite(first), first * 20, -1)).astype(int)
    if np.any((ticks > 2400) | (ticks == 0) | (ticks < -1)):
        raise ValueError("Contact outside the replay")
    if not np.allclose(np.where(ticks == -1, np.inf, ticks / 20.0), first, rtol=0, atol=1e-10):
        raise ValueError("Misaligned contact")
    result = {"first": ticks.tolist()}
    for sec in SECONDS:
        time, pos, _, _ = state["traj"][sec * 20 - 1]
        if abs(time - sec) > 1.0e-9 or pos.shape != x.shape or pos.shape != (200, 10):
            raise ValueError("Missing displacement sample")
        delta = pos - x
        if np.any(~np.isfinite(delta)) or np.any(delta < -1.0e-8):
            raise ValueError("Invalid motion")
        result[str(sec)] = delta.mean(1).tolist()
    return result


def replay(r):
    item = {k: r[k] for k in ff.FIELDS}
    item["last"] = 2 * len(r["v"])
    if not ba.b.accepted(r):
        return item
    v = int(r["fog"].strip("SLF"))
    engine = ba.b.simulator()
    lead = sv.path(r)
    fp, law, x, u = ba.b.population("nuScenes", v)
    for rule in RULES:
        params = ba.parameters(fp, v, rule)
        out = engine.D.simulate(
            lead, params, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=200
        )
        if engine.D.init_state_mismatch(out["init_aware"], x, lead, params["rvis"], law["L"]):
            raise ValueError("Different initial conditions")
        item[rule] = extract(out, x)
        del out
    return item


def select(records, model):
    rows = [r for r in records if r["policy"] == model and r["phase"] == "delay"]
    co.check(rows, [model], ["delay"])
    return [r for r in rows if r["arm"] == "tight"]


def validate(data, records, advice, models):
    index = ff.to_index(r for r in data if r["policy"] in models)
    ref = ff.to_index(r for r in advice if r["policy"] in models and r["arm"] == "tight")
    base = ff.to_index(r for m in models for r in select(records, m))
    if set(index) != set(base) or set(index) != set(ref) or len(index) != 80 * len(models):
        raise ValueError("Incomplete comparison")
    for k, r in index.items():
        actual = ba.b.accepted(base[k])
        if r["last"] != len(base[k]["v"]) * 2 or any(
            (rule in r) != actual or (rule in ref[k]) != actual for rule in RULES
        ):
            raise ValueError("Stopping or timing mismatch")
        if actual:
            for rule in RULES:
                y = r[rule]
                t = np.asarray(y["first"])
                if (
                    t.shape != (200,)
                    or np.any((t < -1) | (t == 0) | (t > 2400))
                    or bt.encode(t != -1) != ref[k][rule]["any_contact"]
                ):
                    raise ValueError("First contact inconsistent with the original events")
                d = np.asarray([y[str(i)] for i in SECONDS])
                if (
                    d.shape != (3, 200)
                    or not np.isfinite(d).all()
                    or np.any(np.diff(d, axis=0) < -1.0e-8)
                ):
                    raise ValueError("Invalid distance record")
    return index


def estimate(n, changes, draws):
    if not n.sum():
        return None
    delta = changes[1] - changes[0]
    obs = changes.sum((1, 2)) / (n.sum() * 200.0)
    result = dict(averages=obs.tolist(), difference=float(obs[1] - obs[0]))
    if draws:
        w, _ = roads.draw_sums(co.NUSCENES, "log", draws=draws)
        size = w @ n
        take = size > 0
        samples = (w[take] @ delta) / size[take, None]
        cols = np.random.default_rng(2026122904).integers(0, 200, (draws, 200))
        if not take.any():
            return dict(result, valid=0, ci=None)
        rates = np.take_along_axis(samples, cols[take], axis=1).mean(axis=1)
        result["ci"] = np.percentile(rates, [2.5, 97.5]).tolist()
        result["valid"] = int(take.sum())
    return result


def collect(index, models, v=None, draws=0):
    n = np.zeros(len(co.NUSCENES), int)
    good = np.zeros_like(n)
    marks = ("4", "8", "12", "recorded", "120")
    passes = {k: np.zeros((2, len(n), 200), int) for k in marks}
    motion = {str(s): np.zeros((2, len(n), 200)) for s in SECONDS}
    for k, item in index.items():
        if k[0] not in models or (v and int(k[3].strip("SLF")) != v):
            continue
        j = co.NUSCENES.index(k[2])
        n[j] += 1
        if "ten" not in item:
            continue
        good[j] += 1
        for a, rule in enumerate(RULES):
            time = np.array(item[rule]["first"])
            for label in marks:
                limit = item["last"] if label == "recorded" else 20 * int(label)
                passes[label][a, j] += (time < 0) | (time > limit)
            for label in motion:
                motion[label][a, j] += np.asarray(item[rule][label])
    result = {"approaches": int(n.sum()), "qualifying": int(good.sum())}
    result["distance"] = {
        label: estimate(good, q, draws if label == "8" else 0) for label, q in motion.items()
    }
    result["clear"] = {
        label: dict(
            estimate(n, q, draws if label in ("recorded", "120") else 0) or {},
            counts=q.sum((1, 2)).tolist(),
        )
        for label, q in passes.items()
    }
    return result


def standardize(by_vis):
    if any(not v["qualifying"] for v in by_vis.values()):
        return None
    x = np.array([by_vis[v]["distance"]["8"]["averages"] for v in VIS])
    meters = np.array([1.0, 2.0, 1.0]) @ x / 4
    return dict(averages=meters.tolist(), difference=float(meters[1] - meters[0]))


def report(data, records, advice, draws=10000):
    index = validate(data, records, advice, co.POLICIES)
    out = {}
    for label, models in [("all", co.POLICIES)] + [(m, [m]) for m in co.POLICIES]:
        full = collect(index, models, draws=draws)
        by = {v: collect(index, models, v) for v in VIS}
        for s in full["clear"]:
            if np.any(
                sum(np.array(a["clear"][s]["counts"]) for a in by.values()) != full["clear"][s]["counts"]
            ):
                raise ArithmeticError("Strata disagree with the full sample")
        out[label] = dict(full=full, by_visibility=by, standardized=standardize(by))
    return out


def read():
    with gzip.open(FILE, "rt", encoding="utf-8") as f:
        return [json.loads(z) for z in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    source = co.read()
    rows = read()
    if args.simulate:
        rebuilt = ff.to_index(replay(r) for m in co.POLICIES for r in select(source, m))
        for k, record in ff.to_index(rows).items():
            row = rebuilt[k]
            if row["last"] != record["last"]:
                raise ValueError("Different observation window")
            for a in RULES:
                if a in record:
                    if record[a]["first"] != row[a]["first"]:
                        raise ValueError("Mismatched contacts")
                    for s in SECONDS:
                        np.testing.assert_allclose(record[a][str(s)], row[a][str(s)], rtol=0, atol=1.0e-8)
    print(json.dumps(report(rows, source, ba.read()), indent=2, allow_nan=False))
