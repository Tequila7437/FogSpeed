"""Can drivers use a report as a signal to change speed without knowing visibility?

Choose before each approach a speed for the start and a speed for the first
report. Run python3 -m fogspeed.report_signal or add --simulate for new replays.
"""

import argparse
import gzip
import importlib.util
from itertools import product
import json
from types import SimpleNamespace

import numpy as np

from . import alert, early_estimate as early, provisional_limits as original

fixed, limits, transfer = original.fixed, original.limits, original.transfer
FILE = limits.co.RESULTS / "report_signal.jsonl.gz"
INITIAL, DATASETS, N = original.INITIAL, original.DATASETS, original.N
FINAL = ("10", "20", "40")
CHANGES = tuple((i, f) for f in FINAL for i in INITIAL if i != f)
OPTIONS = tuple(i + "_to_" + f for i, f in CHANGES) + fixed.OPTIONS
SEED = 2026123003


def simulate(source, r, last):
    """Only the desired speed changes at the first report. Drivers retain their state."""
    row = {k: r[k] for k in (*transfer.KEY, "report")}
    row["source"] = source
    row["after"] = last
    if not limits.co.accepted(r):
        return row
    v = int(r["fog"][-2:])
    fp, law, x, u = limits.law.initial(source, v, "standard")
    path = limits.law.lead_path(r)
    if last not in FINAL:
        raise ValueError("Unknown speed at report")
    later = limits.speeds(fp, v, last)["v0"]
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


def check(row, r, observed, ref):
    if any(row[k] != r[k] for k in (*transfer.KEY, "report")) or row["after"] not in FINAL:
        raise ValueError("Unpaired recording or unknown action")
    last = row["after"]
    needed = {*transfer.KEY, "report", "source", "after"}
    if limits.co.accepted(r):
        needed.update(INITIAL)
    if set(row) != needed or row["source"] != observed["source"]:
        raise ValueError("Missing or extra setting")
    if "wait" not in row:
        if "wait" in observed:
            raise ValueError("Eligibility mismatch")
        return
    same = ref[0][transfer.key(r)][last]
    for first in INITIAL:
        z = row[first]
        if (
            set(z) != {"meters", "four", "strike"}
            or len(z["meters"]) != N
            or not 0 < z["four"] <= np.mean(z["meters"]) < 100
        ):
            raise ValueError("Invalid distances")
        limits.bt.decode(z["strike"])
        if first == last:
            if z["strike"] != same["strike"]:
                raise ValueError("A constant rule changed")
            np.testing.assert_allclose(z["meters"], same["meters"], atol=1.0e-8, rtol=0)
        control = observed[first]
        agree = last == r["fog"][-2:] or r["report"] is None
        if agree and z["strike"] != control["strike"]:
            raise ValueError("Reports differ for the same action")
        for t, k in [(40, "four"), (80, "meters")]:
            if agree or r["report"] >= t:
                np.testing.assert_allclose(z[k], control[k], atol=1.0e-8, rtol=0)


def sample(q, ref):
    if "wait" not in q["10"]:
        return None
    k = transfer.key(q["10"])
    usual = [ref[0][k][a] for a in fixed.METHODS]
    extra = [q[f][i] for i, f in CHANGES]
    four = [e["four"] for e in extra] + [ref[1][k][a]["4"]["mean"] for a in fixed.METHODS]
    data = np.stack([(z["meters"], ~limits.bt.decode(z["strike"])) for z in extra + usual])
    return data.transpose(2, 0, 1), np.asarray(four)


def contrast(items, resample=False):
    blocks = (
        fixed.roads.units(limits.co.NUSCENES, "log")[0]
        if resample
        else [set(r["street"] for r, z in items)]
    )
    index = {k: i for i, g in enumerate(blocks) for k in g}
    totals = np.zeros((len(blocks), N, len(OPTIONS) + 1, 2))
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
        for k, (x, y), d in zip((*OPTIONS, "ten"), point, short / n)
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
    out["all"] = original.optimum(point, draws, OPTIONS, 0)
    out["at_success"] = original.optimum(point, draws, OPTIONS, 1)
    out["at_four"] = original.optimum(four, None, OPTIONS, 0)
    return out


def report(rows, regenerate=False):
    original_rows = original.read()
    if len(rows) != 1620 or len(original_rows) != 540:
        raise ValueError("Unexpected approach count")
    records = limits.co.read()
    answer = {}
    for s in DATASETS:
        ref = original.archived(s)
        models = limits.co.POLICIES
        truth = {transfer.key(r): r for m in models for r in original.runs(s, m, records)}
        previous = {transfer.key(q): q for q in original_rows if q["source"] == s}
        groups = {k: {} for k in truth}
        if set(previous) != set(truth):
            raise ValueError("Missing recorded approaches")
        for q in rows:
            if q["source"] != s:
                continue
            k = transfer.key(q)
            r = truth[k]
            check(q, r, previous[k], ref)
            last = q["after"]
            if last in groups[k]:
                raise ValueError("Repeated action")
            groups[k][last] = q
            if regenerate:
                fresh = simulate(s, r, last)
                for name in INITIAL:
                    if name in fresh:
                        if q[name]["strike"] != fresh[name]["strike"]:
                            raise ValueError("New contact outcome")
                        for attr in ("four", "meters"):
                            np.testing.assert_allclose(
                                q[name][attr], fresh[name][attr], rtol=0, atol=1.0e-8
                            )
        if any(set(x) != set(FINAL) for x in groups.values()):
            raise ValueError("Incomplete comparison")
        values = [(r, sample(groups[k], ref)) for k, r in truth.items()]
        stats = {m: contrast([(r, z) for r, z in values if r["policy"] == m]) for m in models}
        stats["pooled"] = contrast(values, s == DATASETS[0])
        if s == DATASETS[1]:
            for j, streets in enumerate(fixed.roads.SESSIONS, 1):
                stats["session_" + str(j)] = contrast(
                    [(r, z) for r, z in values if r["street"] in streets]
                )
        answer[s] = stats
    return answer


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(row) for row in f]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), cli.parse_args().simulate), indent=2, allow_nan=False))
