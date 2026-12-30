"""Replay speed advice when only some following drivers act on visibility.

Run python -m fogspeed.participation for paired results. Append --simulate
to rerun all approaches with the same platoons and recipient assignments.
"""

import argparse
from functools import lru_cache
import gzip
from itertools import product
import json
import numpy as np
from . import braking_advice as ba, braking_traffic as bt, cohort as co
from . import following as ff, matched, new_drivers as nd, roads

FILE = co.RESULTS / "participation.jsonl.gz"
BATCHES = (0, *nd.BATCHES)
LEVELS = ("0", "2", "5", "8", "10", "front", "rear")
PRIMARY = ("0", "5", "10")
FIELDS = (*ff.FIELDS, "batch")
VIS = (10, 20, 40)


@lru_cache(None)
def ranks(batch):
    if batch not in BATCHES:
        raise ValueError("Unknown platoon sample")
    rng = np.random.default_rng(2026122980 + batch)
    order = np.array([rng.permutation(10) for _ in range(200)])
    value = order.argsort(axis=1)
    value.flags.writeable = False
    return value


def recipients(batch, mode):
    if mode not in LEVELS:
        raise ValueError(mode)
    roll = ranks(batch)
    if mode in ("front", "rear"):
        first = np.broadcast_to(np.arange(10) < 5, roll.shape)
        return first if mode == "front" else ~first
    return roll < int(mode)


def settings(fp, visibility, batch, mode):
    sel = recipients(batch, mode)
    limit = ba.b.limit(visibility, 10)
    initial = fp["v0"]
    if initial.shape != sel.shape or not np.all((initial > 0) & np.isfinite(initial)):
        raise ValueError("Invalid desired speeds")
    target = np.where(sel, np.minimum(initial, limit), initial)
    return dict(fp, v0=target)


def first_position(when):
    """One-based first striking follower, zero for no impact, 11 for ties."""
    when = np.asarray(when, float)
    if when.ndim != 2 or when.shape[1] != 10 or np.any(when <= 0) or np.any(np.isinf(when)):
        raise ValueError("Invalid time of contact")
    t = np.where(np.isnan(when), np.inf, when)
    low = t.min(axis=1, keepdims=True)
    match = (t == low) & np.isfinite(t)
    count = match.sum(axis=1)
    return np.where(count == 0, 0, np.where(count == 1, 1 + t.argmin(axis=1), 11))


def encode(state):
    ff.collapse(state)
    con = np.isfinite(state["t_crash"])
    if not np.array_equal(con, state["collided"]) or not np.array_equal(
        con, np.isfinite(state["impact"])
    ):
        raise ValueError("Contact flags differ")
    pos = first_position(state["t_crash"]).astype(np.uint8)
    return dict(first=pos.tobytes().hex(), immediate=bt.encode(state["conflict"][:, 0]))


def decode(event):
    pos = np.frombuffer(bytes.fromhex(event["first"]), np.uint8)
    near = bt.decode(event["immediate"])
    if len(pos) != 200 or np.any(pos > 11) or np.any((pos == 1) & ~near):
        raise ValueError("Invalid event record")
    return pos, near


def population(batch, visibility):
    return nd.drivers(batch, visibility) if batch else ba.b.population("nuScenes", visibility)


def trial(row, batch, modes):
    entry = {k: row[k] for k in ff.FIELDS}
    entry["batch"] = batch
    if row["arm"] != "tight" or row["kind"] != "st" or row["phase"] != "delay":
        raise ValueError("Expected approaches with real-time reports and the waypoint limit")
    if not ba.b.accepted(row):
        return entry
    sim = ba.b.simulator()
    visibility = int(row["fog"].lstrip("SLF"))
    fp, law, x, u = population(batch, visibility)
    speed = [*row["v"], row["final_speed"]]
    if speed[-1] > 0:
        speed.append(0.0)
    track = sim.S.leader_track(np.arange(len(speed)) * 0.1, speed)
    for mode in modes:
        q = settings(fp, visibility, batch, mode)
        state = sim.D.simulate(track, q, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm")
        if sim.D.init_state_mismatch(state["init_aware"], x, track, q["rvis"], law["L"]):
            raise ValueError("A driver starts with the wrong state")
        entry[mode] = encode(state)
    return entry


def runs(records, model):
    part = [r for r in records if r["phase"] == "delay" and r["policy"] == model]
    co.check(part, [model], ["delay"])
    selected = [r for r in part if r["arm"] == "tight"]
    if len(selected) != 80:
        raise ValueError("Expected 80 approaches")
    return selected


def check_reference(entry, ref):
    if any(entry[k] != ref[k] for k in ff.FIELDS) or ref.get("batch", 0) != entry["batch"]:
        raise ValueError("Mismatched drivers or approach")
    for level, name in (("0", "none"), ("10", "ten")):
        if (level in entry) != (name in ref):
            raise ValueError("Stopping outcome changed")
        if level in entry:
            pos, near = decode(entry[level])
            if (
                bt.encode(pos > 0) != ref[name]["any_contact"]
                or bt.encode(near) != ref[name]["immediate"]
            ):
                raise ValueError("Event differs at an endpoint")


def references(batch):
    return ff.to_index(
        r
        for r in (nd.read() if batch else ba.read())
        if r.get("batch", 0) == batch and r["arm"] == "tight"
    )


def score(entry, mode):
    if mode not in entry:
        if any(m in entry for m in LEVELS):
            raise ValueError("Missing recipient group")
        return np.zeros((2, 200), dtype=bool)
    pos, near = decode(entry[mode])
    return np.stack([pos == 0, ~near])


def check(rows, batch, models, ref):
    ids = set(product(models, ["st"], co.NUSCENES, co.STOP, "HJ", ["tight"]))
    records = ff.to_index(rows)
    if set(records) != ids:
        raise ValueError("Incomplete sample")
    modes = PRIMARY if batch else LEVELS
    for key, r in records.items():
        if r["batch"] != batch or set(r) - set(FIELDS) != (set(modes) if "0" in r else set()):
            raise ValueError("Inconsistent assignments")
        check_reference(r, ref[key])
        if "0" in r:
            for mode in modes:
                decode(r[mode])
    return records


def contrast(difference, draws=10000):
    """Sample road and recording groups, then whole columns of platoons."""
    d = np.asarray(difference, float)
    if d.shape != (10, 200) or not np.isfinite(d).all():
        raise ValueError("Expected ten scenes and 200 platoons")
    rng = np.random.default_rng(2026122989)
    ids = co.NUSCENES
    blocks = roads.units(ids, "log")[0]
    ix = np.array([next(i for i, g in enumerate(blocks) if s in g) for s in ids])
    weights = rng.multinomial(len(blocks), [1 / len(blocks)] * len(blocks), size=draws)[:, ix]
    counts = rng.multinomial(200, [0.005] * 200, size=draws)
    values = ((weights @ d) * counts).sum(1) / weights.sum(1) / 200
    sums = np.array([d[ix == i].sum() for i in range(len(blocks))])
    flips = np.asarray(list(product((-1, 1), repeat=len(blocks))))
    p = np.mean(abs(flips @ sums) >= abs(sums.sum()) - 1.0e-9)
    leave = [float(d[ix != i].mean()) for i in range(len(blocks))]
    means = d.mean(1)
    return dict(
        change=float(d.mean()),
        median=float(np.median(means)),
        scenes=[int((means < 0).sum()), int((means == 0).sum()), int((means > 0).sum())],
        ci=np.quantile(values, [0.025, 0.975]).tolist(),
        p=float(p),
        leave=[min(leave), max(leave)],
    )


def adjacency(position, decreased):
    """Count adjacent follower pairs and the positions of unique first contacts.

    Pair order is unchanged/unchanged, unchanged/lower, lower/unchanged,
    lower/lower. The first member is the vehicle ahead. Exclude the pair
    formed by the test vehicle and its immediate follower.
    """
    lowered = np.asarray(decreased)
    first = np.asarray(position)
    if (
        lowered.dtype != bool
        or lowered.shape != (len(first), 10)
        or first.ndim != 1
        or np.any((first < 0) | (first > 11))
    ):
        raise ValueError("Bad position or speed mask")
    code = 2 * lowered[:, :-1].astype(int) + lowered[:, 1:].astype(int)
    contacts = (first >= 2) & (first <= 10)
    head = np.bincount(code[contacts, first[contacts].astype(int) - 2], minlength=4)
    return np.stack([np.bincount(code.ravel(), minlength=4), head])


def summarize(rows, batch, models, ref, draws=10000):
    valid = check(rows, batch, models, ref)
    modes = PRIMARY if batch else LEVELS
    per_scene = np.zeros((len(models), len(modes), 2, 10, 200), int)
    fog = np.zeros((len(VIS), len(modes), 2), int)
    total = np.zeros(len(VIS), int)
    stops = np.zeros(len(VIS), int)
    pairs = np.zeros((len(VIS), 2, 4), int)
    other = np.zeros((len(VIS), 2), int)
    masks = {}
    for item in valid.values():
        i = models.index(item["policy"])
        j = co.NUSCENES.index(item["street"])
        v = int(item["fog"].lstrip("SLF"))
        w = VIS.index(v)
        total[w] += 200
        stops[w] += int("0" in item)
        for k, mode in enumerate(modes):
            b = score(item, mode)
            per_scene[i, k, :, j] += b
            fog[w, k] += b.sum(1)
        if "5" not in item:
            continue
        if v not in masks:
            initial = population(batch, v)[0]
            masks[v] = settings(initial, v, batch, "5")["v0"] < initial["v0"]
        pos, _ = decode(item["5"])
        pairs[w] += adjacency(pos, masks[v])
        other[w] += [int((pos == 1).sum()), int((pos == 11).sum())]
    failures = 200 * stops - fog[:, modes.index("5"), 0]
    if not np.array_equal(pairs[:, 1].sum(1) + other.sum(1), failures) or not np.array_equal(
        pairs[:, 0].sum(1), 1800 * stops
    ):
        raise ValueError("Incomplete first-contact counts")
    aggregate = per_scene.sum(0)
    if not np.array_equal(aggregate.sum((2, 3)), fog.sum(0)):
        raise ValueError("Missing fog condition")

    def totals(data):
        return {mode: t.tolist() for mode, t in zip(modes, data)}

    summary = dict(
        approaches=len(rows),
        successful_stops=int(stops.sum()),
        all=totals(aggregate.sum((2, 3))),
        policies={m: totals(a.sum((2, 3))) for m, a in zip(models, per_scene)},
        fog={
            str(v): dict(
                n=int(total[w]),
                stops=int(stops[w]),
                counts=totals(fog[w]),
                pairs=pairs[w].tolist(),
                first_and_tied=other[w].tolist(),
            )
            for w, v in enumerate(VIS)
        },
    )
    diffs = {}
    groups = {"all": aggregate[:, 0] / (8 * len(models))}
    groups.update({m: per_scene[i, :, 0] / 8 for i, m in enumerate(models)})
    for name, g in groups.items():
        diffs[name] = {
            a + "_" + b: contrast(g[modes.index(b)] - g[modes.index(a)], draws)
            for a, b in (("0", "5"), ("5", "10"))
        }
    summary["effects"] = diffs
    summary["adjusted"] = matched.holm({k: t["p"] for k, t in diffs["all"].items()})
    return summary


def read():
    with gzip.open(FILE, "rt", encoding="utf-8") as f:
        return [json.loads(t) for t in f]


def report(rows):
    if len(rows) != len(BATCHES) * 320:
        raise ValueError("Expected 320 records per driver sample")
    return {
        str(j): summarize([r for r in rows if r["batch"] == j], j, co.POLICIES, references(j))
        for j in BATCHES
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    options = parser.parse_args()
    data = read()
    results = report(data)
    if options.simulate:
        records = co.read()
        for j in BATCHES:
            actual = ff.to_index(r for r in data if r["batch"] == j)
            rebuilt = ff.to_index(
                trial(r, j, PRIMARY if j else LEVELS) for m in co.POLICIES for r in runs(records, m)
            )
            if actual != rebuilt:
                raise ValueError("Mismatch in partial use of speed advice")
    print(json.dumps(results, indent=2))
