"""Do the timing results require simultaneous speed changes?

Each driver either waits for the reaction time already drawn for that driver
or waits for the mean delay in the platoon. These are sensitivity tests.
Run python3 -m fogspeed.adoption and append --simulate to replay the drives.
"""

import argparse
import gzip
from itertools import product
import json

import numpy as np

from . import alert as a, roads

FILE = a.co.RESULTS / "adoption.jsonl.gz"
MODES = ("individual_start", "individual_report", "mean_start", "mean_report")
REFERENCE = ("start", "report_time", "1s", "2s", "3s")
SEED = 2026122917


def delays(tau, shared):
    """Round each response up to the next traffic update, then match the mean."""
    t = np.asarray(tau)
    if t.ndim != 2 or not t.size or np.any(t < 0) or not np.isfinite(t).all():
        raise ValueError("Expected a finite response delay per driver")
    tick = np.ceil(t * 20).astype(int)
    if shared:
        avg = np.floor(tick.mean(1, keepdims=True) + 0.5).astype(int)
        return np.broadcast_to(avg, tick.shape)
    return tick


def onset(mode, tau, report):
    if report is None:
        raise ValueError("A stop needs a report")
    ref = a.step("report_time", report)
    if mode in REFERENCE:
        return np.full(tau.shape, a.step(mode, report), int)
    if mode not in MODES:
        raise ValueError("Unknown response schedule")
    base = ref if mode.endswith("report") else 0
    return base + delays(tau, mode.startswith("mean"))


def contacts(track, fp, law, pos, velocity, cap, activation):
    """Evaluate contact once per platoon. Ignore further motion of a platoon after its first impact."""
    sim = a.pt.ba.b.simulator()
    t, speed, position, present = track
    if not np.all(present) or not np.allclose(t, np.arange(len(t)) * 0.05, rtol=0, atol=1e-10):
        raise ValueError("Expected a continuous 20 Hz speed trace")
    u = velocity.copy()
    x = pos.copy()
    if not (u.shape == x.shape == cap.shape == activation.shape == fp["v0"].shape):
        raise ValueError("Inconsistent platoon shapes")
    if (
        activation.dtype.kind not in "iu"
        or np.any(activation < 0)
        or not np.all((cap > 0) & (cap <= fp["v0"]))
    ):
        raise ValueError("Invalid update time or desired speed")
    if np.any(-np.diff(np.column_stack((np.full(len(x), position[0]), x)), axis=1) <= law["L"]):
        raise ValueError("Overlapping vehicles at the start")
    seen = np.zeros_like(x, bool)
    acquired = np.full_like(x, -np.inf, dtype=float)
    hit = np.zeros(len(u), bool)
    for j, now in enumerate(t[:-1]):
        g = np.column_stack((np.full(len(x), position[j]), x[:, :-1])) - law["L"] - x
        closing = u - np.column_stack((np.full(len(x), speed[j]), u[:, :-1]))
        in_view = g <= fp["rvis"]
        if j:
            acquired[in_view & ~seen] = now
        seen = in_view
        reacts = in_view & (now - acquired >= fp["tau"])
        target = np.where(activation <= j, cap, fp["v0"])
        free = sim.S.a_free(u, target, law["a"], law["b"], law["delta"])
        accel = sim.S.a_idm(g, u, closing, target, law)
        accel = np.where(reacts, np.maximum(accel, -fp["bmax"]), free)
        v = u + 0.05 * accel
        stop = v < 0
        v = np.maximum(v, 0.0)
        move = 0.5 * (u + v) * 0.05
        move[stop] = -0.5 * u[stop] ** 2 / accel[stop]
        x += move
        u = v
        gaps = np.column_stack((np.full(len(x), position[j + 1]), x[:, :-1])) - law["L"] - x
        hit |= np.any(gaps <= 0, axis=1)
        if np.all(hit):
            break
        if hit.any():
            u[hit] = 0.0
            x[hit] = pos[hit]
    return hit


def run(r, modes=MODES):
    if r["kind"] != "st" or r["arm"] != "tight" or r["phase"] != "delay":
        raise ValueError("Expected a stopped-car approach with real-time detection")
    item = {k: r[k] for k in (*a.ff.FIELDS, "report")}
    if not a.pt.ba.b.accepted(r):
        return item
    visibility = int(r["fog"][-2:])
    p, law, x, u = a.pt.population(0, visibility)
    cap = a.pt.ba.parameters(p, visibility, "ten")["v0"]
    speeds = [*r["v"], r["final_speed"]]
    if speeds[-1] > 0:
        speeds.append(0.0)
    plan = a.pt.ba.b.simulator().S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    for mode in modes:
        activation = onset(mode, p["tau"], r["report"])
        item[mode] = a.bt.encode(contacts(plan, p, law, x, u, cap, activation))
    return item


def verify(record, ref, control):
    equals = (*a.ff.FIELDS, "report")
    if any(record[f] != ref[f] for f in equals) or ref["batch"] != 0:
        raise ValueError("Different trajectory or batch")
    modes = REFERENCE if control else MODES
    if set(record) != set(equals).union(modes if "start" in ref else ()):
        raise ValueError("Missing result or mismatched stopping outcome")
    if "start" in ref:
        for key in modes:
            a.bt.decode(record[key])
            if control and record[key] != ref[key]["any_contact"]:
                raise ValueError("Failed to reproduce a simultaneous response")


def totals(x, draws=10000):
    """Count successful individual replays. An unsuccessful stop yields no successes."""
    x = np.asarray(x)
    if (
        x.shape != (4, 4, 10, 200)
        or np.any(x < 0)
        or np.any(x > 8)
        or x.dtype.kind not in "iu"
        or draws < 1
    ):
        raise ValueError("Expected four policies, four schedules and eight drives per street")
    names = a.co.NUSCENES
    groups = roads.units(names, "log")[0]
    index = np.array([next(j for j, h in enumerate(groups) if s in h) for s in names])
    ng = len(groups)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(ng, [1 / ng] * ng, size=draws)[:, index]
    members = rng.multinomial(200, [0.005] * 200, size=draws)

    def estimate(z):
        d = z / 32.0
        rates = ((weights @ d) * members).sum(1) / weights.sum(1) / 200
        return dict(rate=float(d.mean()), ci=np.quantile(rates, [0.025, 0.975]).tolist())

    def compare(d):
        totals = np.array([d[index == j].sum() for j in range(ng)])
        flips = np.array(list(product([-1, 1], repeat=ng)))
        value = estimate(d)
        omit = index != np.argmax(abs(totals))
        change = d.mean(1) / 32
        value.update(
            p=float(np.mean(np.abs(flips @ totals) >= abs(totals.sum()))),
            median=float(np.median(change)),
            positive=int(sum(change > 0)),
            negative=int(sum(change < 0)),
            omit_largest=float(d[omit].mean() / 32),
        )
        return value

    z = x.astype(int).sum(0)
    comparisons = {"start_vs_report": compare(z[0] - z[1]), "individual_vs_mean": compare(z[0] - z[2])}
    raw = {k: v["p"] for k, v in comparisons.items()}
    return dict(
        counts={k: int(r.sum()) for k, r in zip(MODES, z, strict=True)},
        policies={k: r.sum((1, 2)).tolist() for k, r in zip(a.co.POLICIES, x, strict=True)},
        joint={k: estimate(r) for k, r in zip(MODES, z, strict=True)},
        contrasts=comparisons,
        adjusted=a.matched.holm(raw),
    )


def report(records):
    base = a.check([k for k in a.read() if k["batch"] == 0], 0, a.co.POLICIES)
    grouped = a.ff.to_index(records)
    if grouped.keys() != base.keys():
        raise ValueError("Missing or extra approaches")
    x = np.zeros((4, 4, 10, 200), int)
    for key, r in grouped.items():
        verify(r, base[key], False)
        if MODES[0] not in r:
            continue
        m = a.co.POLICIES.index(r["policy"])
        street = a.co.NUSCENES.index(r["street"])
        for j, mode in enumerate(MODES):
            x[m, j, street] += ~a.bt.decode(r[mode])
    return totals(x)


def read():
    with gzip.open(FILE, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    data = read()
    print(json.dumps(report(data), indent=2, allow_nan=False))
    if parser.parse_args().simulate:
        runs = a.co.read()
        expected = a.ff.to_index(data)
        ref = a.ff.to_index([r for r in a.read() if not r["batch"]])
        for model in a.co.POLICIES:
            for case in a.pt.runs(runs, model):
                identity = tuple(case[k] for k in a.ff.FIELDS)
                verify(run(case, REFERENCE), ref[identity], True)
                if run(case) != expected[identity]:
                    raise ValueError("Different response outcome")
        print("All reference and staggered responses match.")
