"""When should followers act on the available sight distance?

Run python -m fogspeed.alert for paired results. Add --simulate to repeat
the platoon tests, keeping the vehicle trajectories and the advice fixed.
"""

import argparse
import gzip
import json
from itertools import product

import numpy as np

from . import cohort as co, following as ff, matched
from . import participation as pt, braking_traffic as bt

FILE = co.RESULTS / "alert.jsonl.gz"
REFERENCE = ("none", "start")
TIMES = ("start", "1s", "2s", "3s", "report_time", "none")
KEYS = (*ff.FIELDS, "batch", "report")


def methods(batch):
    if batch not in pt.BATCHES:
        raise ValueError("Invalid platoon sample")
    return ("start", "report_time", "none") if batch else TIMES


def step(mode, report):
    """Convert the braking report index at 10 Hz to the traffic step at 20 Hz."""
    if report is not None and (type(report) is not int or report < 0):
        raise ValueError("Invalid report step")
    if mode == "report_time":
        return None if report is None else 2 * report
    return {"none": None, "start": 0, "1s": 20, "2s": 40, "3s": 60}[mode]


def integrate(track, fp, law, x0, u0, limit, onset, history=False, observe=None):
    """Run the intelligent driver model with a single change of desired speed."""
    sim = pt.ba.b.simulator()
    t, speed, position, present = track
    dt = sim.C.DT
    if not (
        dt == 0.05 and np.all(present) and np.allclose(t, np.arange(len(t)) * dt, rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected a continuous trace at 20 Hz")
    if onset is not None and (type(onset) is not int or not 0 <= onset < len(t) - 1):
        raise ValueError("Invalid activation step")
    x, u = x0.copy(), u0.copy()
    target = fp["v0"]
    if (
        x.shape != u.shape
        or x.shape != target.shape
        or x.shape != limit.shape
        or not np.all((0 < limit) & (limit <= target))
    ):
        raise ValueError("Invalid speed limits or initial states")
    n = len(x)
    length = law["L"]
    crashed = np.zeros_like(x, bool)
    halted = np.zeros(n, bool)
    stopped_at = np.zeros(n)
    seen_at = np.full_like(x, -np.inf)
    visible = np.zeros_like(x, bool)
    conflict = np.zeros(n, bool)
    contact = np.zeros(n, bool)
    path = [] if history else None
    for k, now in enumerate(t[:-1]):
        if k == onset:
            target = limit
        lead = np.where(halted, stopped_at, position[k])
        upstream = np.where(halted, 0.0, speed[k])
        gap = np.column_stack((lead, x[:, :-1])) - length - x
        closing = u - np.column_stack((upstream, u[:, :-1]))
        current = (gap <= fp["rvis"]) & ~crashed
        if k:
            seen_at[current & ~visible] = now
        visible = current
        d, g = closing[:, 0], gap[:, 0]
        toward = (d > 1e-9) & (g > 0) & ~crashed[:, 0]
        conflict[toward] |= (g[toward] / d[toward] < sim.C.TTC_STAR) | (
            d[toward] ** 2 / (2 * g[toward]) > sim.C.DRAC_STAR
        )
        free = sim.S.a_free(u, target, law["a"], law["b"], law["delta"])
        follow = sim.S.a_idm(gap, u, closing, target, law)
        reacts = visible & (now - seen_at >= fp["tau"])
        acc = np.where(reacts, np.maximum(follow, -fp["bmax"]), free)
        acc[crashed] = 0
        v = u + acc * dt
        stop = v < 0
        v = np.maximum(v, 0.0)
        dx = 0.5 * (u + v) * dt
        dx[stop] = u[stop] * u[stop] / (-2 * acc[stop])
        next_x = x + np.where(crashed, 0.0, dx)
        v[crashed] = 0.0
        front = np.where(halted, stopped_at, position[k + 1])
        ahead = np.column_stack((front, next_x[:, :-1]))
        hit = (ahead - length - next_x <= 0) & ~crashed
        if observe is not None:
            observe(k, u, acc, hit)
        if hit.any():
            contact |= hit.any(axis=1)
            conflict |= hit[:, 0]
            for i, j in zip(*np.nonzero(hit)):
                crashed[i, j] = True
                v[i, j] = 0.0
                next_x[i, j] = ahead[i, j] - length
                if j == 0:
                    halted[i] = True
                    stopped_at[i] = front[i]
                else:
                    crashed[i, j - 1] = True
                    v[i, j - 1] = 0.0
        x, u = next_x, v
        if history:
            path.append((x.copy(), u.copy()))
    return contact, conflict, path


def trial(row, batch, modes):
    data = {k: row[k] for k in (*ff.FIELDS, "report")}
    data["batch"] = batch
    if row["arm"] != "tight" or row["kind"] != "st" or row["phase"] != "delay":
        raise ValueError("Expected the real-time observer with waypoint limits")
    if data["report"] is not None and not 0 <= data["report"] < len(row["v"]):
        raise ValueError("Report outside the driving trace")
    if not pt.ba.b.accepted(row):
        return data
    vis = int(row["fog"].lstrip("SLF"))
    fp, law, x, u = pt.population(batch, vis)
    lim = pt.ba.parameters(fp, vis, "ten")["v0"]
    speeds = [*row["v"], row["final_speed"]]
    if speeds[-1] > 0:
        speeds.append(0.0)
    track = pt.ba.b.simulator().S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    for mode in modes:
        hit, conflict, _ = integrate(track, fp, law, x, u, lim, step(mode, row["report"]))
        data[mode] = {"any_contact": bt.encode(hit), "immediate": bt.encode(conflict)}
    return data


def endpoints(r, ref):
    base = ref[tuple(r[f] for f in ff.FIELDS)]
    if r["batch"] != base.get("batch", 0) or r["report"] != base.get("report", r["report"]):
        raise ValueError("Report or platoon sample mismatch")
    for k, name in (("none", "none"), ("start", "ten")):
        if (k in r) != (name in base):
            raise ValueError("Different stopping outcomes")
        if k in r:
            for f in ("any_contact", "immediate"):
                if r[k][f] != base[name][f]:
                    raise ValueError("Failed to reproduce the reference platoons")


def scores(r, mode):
    if "start" not in r:
        return np.zeros((2, 200), int)
    return np.stack([~bt.decode(r[mode][f]) for f in ("any_contact", "immediate")]).astype(int)


def check(data, batch, models):
    ref = pt.references(batch)
    reported = pt.references(0)
    keys = set(product(models, ["st"], co.NUSCENES, co.STOP, "HJ", ["tight"]))
    rows = ff.to_index(data)
    if rows.keys() != keys:
        raise ValueError("Incomplete or repeated trajectories")
    for key, r in rows.items():
        if r["batch"] != batch or r["report"] != reported[key]["report"]:
            raise ValueError("Incorrect batch or trigger")
        endpoints(r, ref)
        if set(r) != set(KEYS).union(methods(batch) if "start" in r else ()):
            raise ValueError("Missing or unexpected timings")
        if "start" in r:
            if r["report"] is None and r["none"] != r["report_time"]:
                raise ValueError("Advice activated without an observer report")
            for mode in methods(batch):
                scores(r, mode)
    return rows


def totals(data, batch, models=co.POLICIES, draws=10000):
    rows = check(data, batch, models)
    modes = methods(batch)
    z = np.zeros((len(models), len(modes), 2, 10, 200), int)
    breakdown = np.zeros((len(pt.VIS), len(modes), 2), int)
    pairs = np.zeros((len(modes), 2), int)
    times = []
    stops = 0
    for r in rows.values():
        i = models.index(r["policy"])
        j = co.NUSCENES.index(r["street"])
        w = pt.VIS.index(int(r["fog"].lstrip("SLF")))
        keep = "start" in r
        stops += int(keep)
        active = keep and r["report"] is not None
        if active:
            times.append(r["report"])
        for q, mode in enumerate(modes):
            events = scores(r, mode)
            z[i, q, :, j] += events
            breakdown[w, q] += events.sum(axis=1)
            if active:
                pairs[q] += events.sum(axis=1)

    def extract(x):
        return {
            k: {"without_contact": int(v[0]), "immediate": int(v[1])}
            for k, v in zip(modes, x, strict=True)
        }

    all_rows = z.sum(axis=0)
    summary = dict(
        trials=len(rows),
        stops=stops,
        reports=len(times),
        median_report=float(np.median(times) / 10) if times else None,
        all=extract(all_rows.sum(axis=(2, 3))),
        with_report=extract(pairs),
        by_policy={k: extract(v.sum(axis=(2, 3))) for k, v in zip(models, z, strict=True)},
        by_visibility={str(k): extract(v) for k, v in zip(pt.VIS, breakdown, strict=True)},
    )
    if draws:
        a, b = modes.index("start"), modes.index("report_time")
        d = (z[:, a, 0] - z[:, b, 0]) / 8
        summary["primary"] = pt.contrast(d.mean(axis=0), draws)
        effects = {k: pt.contrast(v, draws) for k, v in zip(models, d, strict=True)}
        summary["adjusted"] = matched.holm({k: v["p"] for k, v in effects.items()})
        summary["effects"] = effects
    return summary


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(t) for t in f]


def trial_set(records, model, batch):
    ref = pt.references(batch)
    group = pt.runs(records, model)
    for r in group:
        x = trial(r, batch, methods(batch))
        endpoints(x, ref)
        yield x


def report(data):
    if len(data) != 1600:
        raise ValueError("Expected five samples of 320 approaches")
    values = {}
    for j in pt.BATCHES:
        q = totals([r for r in data if r["batch"] == j], j, draws=0 if j else 10000)
        values[j] = q
        print(
            "Sample",
            j,
            "trials",
            q["trials"],
            "qualifying stops",
            q["stops"],
            "with a report",
            q["reports"],
        )
        for k, v in q["all"].items():
            print(k, v["without_contact"], v["immediate"], "of", 200 * q["trials"])
        if not j:
            print("Start minus activation on first report", q["primary"])
            print("Qualifying stops with a report", q["with_report"])
            print("By policy", q["by_policy"])
            print("By visibility", q["by_visibility"])
            print("Adjusted probabilities", q["adjusted"])
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    data = read()
    if args.simulate:
        raw = co.read()
        for j, model in product(pt.BATCHES, co.POLICIES):
            selected = [r for r in data if r["batch"] == j and r["policy"] == model]
            if ff.to_index(selected) != ff.to_index(trial_set(raw, model, j)):
                raise ValueError((model, j, "Replay mismatch"))
    report(data)
