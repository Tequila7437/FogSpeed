"""Test whether early speed advice requires strong braking by following drivers.

Run python -m fogspeed.braking_capacity to read the paired records. Add
--simulate to repeat the 120 s replays with and without a common braking limit.
"""

import argparse
import gzip
from itertools import product
import json

import numpy as np

from . import alert, budget, cohort, dense, early_estimate, roads, shared_visibility
from .braking_traffic import encode, decode

FILE = cohort.RESULTS / "braking_capacity.jsonl.gz"
BOUND = 3.4
DRIVERS = 10
SIZE = 200
STEPS = 2400
RATE = 20
TIMINGS = ("wait", "start")
ARMS = ("drawn", "common")
GROUPS = early_estimate.GROUPS
SEED = 2026123011


def key(row):
    return (row["group"], *early_estimate.case(row))


def entries():
    records = cohort.read()
    extra = dense.read()
    dense.check(extra, "LF10")
    recorded = early_estimate.read()
    sources = {key(r): r for r in recorded}
    if not len(sources) == len(recorded) == 940:
        raise ValueError("Missing or repeated reference drives")
    for group, n in GROUPS.items():
        for model in cohort.POLICIES:
            data = early_estimate.trials(group, records, model, extra)
            if len(data) != n:
                raise ValueError("Unexpected approach count")
            for row in data:
                ref = sources.pop((group, *early_estimate.case(row)))
                if cohort.accepted(row) != ("start" in ref):
                    raise ValueError("Stopping outcome differs from the reference")
                yield group, row, ref
    if sources:
        raise ValueError("Unmatched reference drives")


class Events:
    """Record braking at the beginning and new contacts at the end of each step."""

    def __init__(self):
        self.hit = np.zeros(SIZE, np.int16)
        self.strong = np.full(SIZE, -1, np.int16)
        self.moving = np.zeros(SIZE, bool)
        self.tick = 0

    def __call__(self, k, speed, acc, contact):
        if k != self.tick:
            raise ValueError("Unexpected simulation time")
        before = self.hit == 0
        active = acc < -BOUND
        self.moving |= before & ((speed > 0) & active).any(axis=1)
        new = before & (self.strong < 0) & active.any(axis=1)
        self.strong[new] = k
        self.hit[before & contact.any(axis=1)] = k + 1
        self.tick += 1

    def as_dict(self, hit, first):
        if self.tick != STEPS or not np.array_equal(self.hit > 0, hit):
            raise ValueError("Incomplete contact record")
        return dict(
            hit=self.hit.tolist(),
            strong=self.strong.tolist(),
            moving=encode(self.moving),
            first=encode(first),
        )


def replay(group, r):
    out = dict(group=group, **{k: r[k] for k in early_estimate.FIELDS})
    if not cohort.accepted(r):
        return out
    source = "PandaSet" if group == "transfer" else "nuScenes"
    vis = int(r["fog"][-2:])
    params, law, x, v = budget.population(source, vis)
    track = shared_visibility.path(r)
    if not (
        len(track[0]) == STEPS + 1
        and x.shape == v.shape == (SIZE, DRIVERS)
        and budget.simulator().C.BMAX_ALT == BOUND
        and law["b"] < BOUND
        and np.all(params["bmax"] >= BOUND)
    ):
        raise ValueError("Unexpected driving parameters")
    limit = np.minimum(params["v0"], budget.limit(vis, DRIVERS))
    for arm in ARMS:
        fp = params if arm == "drawn" else dict(params, bmax=np.full_like(params["bmax"], BOUND))
        out[arm] = {}
        for timing in TIMINGS:
            onset = 0 if timing == "start" else alert.step("report_time", r["report"])
            events = Events()
            hit, conflict, _ = alert.integrate(track, fp, law, x, v, limit, onset, observe=events)
            out[arm][timing] = events.as_dict(hit, conflict)
    return out


def arrays(q):
    hit = np.asarray(q["hit"])
    strong = np.asarray(q["strong"])
    if (
        hit.shape != strong.shape
        or hit.shape != (SIZE,)
        or hit.dtype.kind != "i"
        or strong.dtype.kind != "i"
    ):
        raise ValueError("Expected 200 step indices")
    if not (np.all((hit >= 0) & (hit <= STEPS)) and np.all((strong >= -1) & (strong < STEPS))):
        raise ValueError("Invalid event time")
    if np.any((hit > 0) & (strong >= hit)) or np.any(decode(q["moving"]) & (strong < 0)):
        raise ValueError("Braking after contact")
    return hit, strong


def validate(out, r, ref):
    qualified = cohort.accepted(r)
    if key(out) != key(ref) or early_estimate.case(out) != early_estimate.case(r):
        raise ValueError("Misaligned approaches")
    names = set(early_estimate.FIELDS) | {"group"}
    if set(out) != names | (set(ARMS) if qualified else set()):
        raise ValueError("Invalid stop or incomplete comparison")
    if not qualified:
        return
    if any(set(out[a]) != set(TIMINGS) for a in ARMS):
        raise ValueError("Missing timing")
    tick = alert.step("report_time", r["report"])
    for timing in TIMINGS:
        original = out["drawn"][timing]
        hit, strong = arrays(original)
        if encode(hit > 0) != ref[timing]["hit"] or original["first"] != ref[timing]["first"]:
            raise ValueError("Reference contacts or conflicts changed")
        before = None if tick is None else encode((hit > 0) & (hit <= tick))
        if before != ref[timing]["by_report"]:
            raise ValueError("Reference contact time differs")
        common = out["common"][timing]
        other, b = arrays(common)
        decode(common["first"])
        if np.any(b >= 0) or np.any((hit != other) & (strong < 0)):
            raise ValueError("The common limit changed an unconstrained replay")
        if np.any((other > 0) & (other <= strong)):
            raise ValueError("Contact moved before the first affected step")
    for arm in ARMS:
        if tick == 0 and out[arm]["wait"] != out[arm]["start"]:
            raise ValueError("Activation at zero should give identical trajectories")


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(line) for line in f]


def compare(rows):
    """Keep nonqualifying approaches in both success denominators."""
    active = [r for r in rows if "drawn" in r]
    out = dict(approaches=len(rows), pairs=SIZE * len(rows), replays=SIZE * len(active))
    out["missing_report"] = sum(r["report"] is None for r in active)
    for arm in ARMS:
        out[arm] = {}
        hit = {}
        for timing in TIMINGS:
            strong = clear = moving = prior = conflict = 0
            events = []
            for r in active:
                q = r[arm][timing]
                steps, demand = arrays(q)
                contact = steps > 0
                events.extend(contact)
                if r["report"] is not None:
                    prior += int(np.sum(contact & (steps <= 2 * r["report"])))
                strong += int((demand >= 0).sum())
                clear += int(np.sum((demand >= 0) & ~contact))
                moving += int(decode(q["moving"]).sum())
                conflict += int(decode(q["first"]).sum())
            y = hit[timing] = np.array(events, bool)
            out[arm][timing] = dict(
                contacts=int(y.sum()),
                successes=int((~y).sum()),
                by_report=prior,
                strong=strong,
                moving=moving,
                strong_without_contact=clear,
                first_conflicts=conflict,
            )
        out[arm].update(
            gained=int(np.sum(hit["wait"] & ~hit["start"])), lost=int(np.sum(~hit["wait"] & hit["start"]))
        )
    return out


def paired(rows, draws=10000):
    """Paired change in overall success, in percentage points."""
    if len(rows) != 320 or any(r["group"] != "realtime" for r in rows):
        raise ValueError("Expected all 320 approaches")
    groups = roads.units(cohort.NUSCENES, "log")[0]
    if len(groups) != 6:
        raise ValueError("Expected six groups of linked roads and recordings")
    which = {s: i for i, g in enumerate(groups) for s in g}
    shifts = {a: np.zeros((len(groups), SIZE), int) for a in ARMS}
    denom = np.zeros(len(groups), int)
    for r in rows:
        i = which[r["street"]]
        denom[i] += 1
        if "drawn" in r:
            for a in ARMS:
                late, early = [np.asarray(r[a][t]["hit"]) > 0 for t in TIMINGS]
                shifts[a][i] += late.astype(int) - early
    rng = np.random.default_rng(SEED)
    group_draws = rng.multinomial(6, [1 / 6] * 6, size=draws)
    platoons = rng.multinomial(SIZE, [1 / SIZE] * SIZE, size=draws)
    answers = {}
    for arm, m in shifts.items():
        n = m.sum(axis=1)
        p = sum(abs(np.dot(d, n)) >= abs(n.sum()) for d in product((-1, 1), repeat=6)) / (2**6)
        delta = np.sum((group_draws @ m) * platoons, axis=1) * 100.0 / (SIZE * (group_draws @ denom))
        per_group = 100.0 * n / (denom * SIZE)
        omit = (n.sum() - n) * 100.0 / (SIZE * (denom.sum() - denom))
        answers[arm] = dict(
            counts=n.tolist(),
            median=float(np.median(per_group)),
            omit=omit.tolist(),
            points=float(100.0 * m.sum() / (SIZE * denom.sum())),
            interval=np.percentile(delta, [2.5, 97.5]).tolist(),
            permutation=float(p),
        )
    return answers


def report(rows, simulate=False):
    index = {key(q): q for q in rows}
    if len(index) != len(rows) or len(index) != 940:
        raise ValueError("Incomplete braking records")
    for group, r, ref in entries():
        out = index.pop(key(ref))
        validate(out, r, ref)
        if simulate and out != replay(group, r):
            raise ValueError(f"Replay differs for {key(out)}")
    if index:
        raise ValueError("Extra braking conditions")
    result = {}
    for group, n in GROUPS.items():
        cases = [r for r in rows if r["group"] == group]
        models = {m: [r for r in cases if r["policy"] == m] for m in cohort.POLICIES}
        if any(len(part) != n for part in models.values()):
            raise ValueError("Unmatched policies")
        result[group] = dict(
            all=compare(cases),
            models={m: compare(part) for m, part in models.items()},
            by_fog={
                f: compare([r for r in cases if r["fog"] == f]) for f in sorted({r["fog"] for r in cases})
            },
            above_10=compare([r for r in cases if int(r["fog"][-2:]) > 10]),
        )
        if group == "realtime":
            result[group]["paired"] = paired(cases)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(read(), args.simulate), sort_keys=True))
