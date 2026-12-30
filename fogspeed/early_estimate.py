"""Give followers a provisional visibility estimate before the first vehicle report.

Run python3 -m fogspeed.early_estimate. Add --simulate to rerun all platoons.
Only the advice given to following drivers changes. The vehicle's recorded
speed, detector output and each driver's actual visual range stay fixed.
"""

import argparse
import gzip
import importlib.util
from itertools import product
import json
from types import SimpleNamespace

import numpy as np

from . import advice_transfer as transfer, alert, budget, cohort, dense, roads
from . import shared_visibility as bias
from .braking_traffic import encode, decode

FILE = cohort.RESULTS / "early_estimate.jsonl.gz"
GROUPS = {"realtime": 80, "dense": 20, "offline": 80, "transfer": 55}
ERRORS = ("low", "high", "higher")
OPTIONS = ("wait", "start", *ERRORS, *(e + "_update" for e in ERRORS))
FIELDS = ("policy", "street", "fog", "seed", "report")
SEED = 2026122923


def case(r):
    return tuple(r[k] for k in FIELDS)


def trials(group, records, model, extra):
    if group == "realtime":
        rows = [
            r
            for r in records
            if r["policy"] == model
            and r["phase"] == "delay"
            and r["arm"] == "tight"
            and r["kind"] == "st"
        ]
    elif group == "dense":
        rows = [r for r in extra if r["policy"] == model]
        if any(
            r["fog"] != "LF10" or r["phase"] != "delay" or r["arm"] != "tight" or r["kind"] != "st"
            for r in rows
        ):
            raise ValueError("Expected the calibrated 10 m comparison")
    elif group in ("offline", "transfer"):
        rows = budget.group(records, "nuScenes" if group == "offline" else "PandaSet", model)
    else:
        raise ValueError(group)
    if len(rows) != GROUPS[group] or len({case(r)[:-1] for r in rows}) != len(rows):
        raise ValueError("Incomplete or repeated conditions")
    return rows


def caps(params, visibility, choice):
    if choice not in OPTIONS:
        raise ValueError(choice)
    original = params["v0"]

    def advised(estimate):
        return np.minimum(original, budget.limit(estimate, 10))

    correct = advised(visibility)
    if choice == "wait":
        return original, correct
    if choice == "start":
        return correct, correct
    mode = choice.split("_")[0]
    initial = advised(bias.estimate(visibility, mode))
    return initial, correct if choice.endswith("_update") else initial


class Update:
    """Use the same selected speed for free and following acceleration on a step."""

    def __init__(self, module, at, first, later):
        self.law = module
        self.tick = 0
        self.at = at
        self.first = first
        self.later = later
        self.pending = None

    def a_free(self, v, original, *params):
        if self.pending is not None:
            raise RuntimeError("Unpaired traffic update")
        new = self.at is not None and self.tick >= self.at
        self.pending = self.later if new else self.first
        return self.law.a_free(v, self.pending, *params)

    def a_idm(self, gap, v, closing, original, law):
        if self.pending is None:
            raise RuntimeError("Missing free acceleration")
        result = self.law.a_idm(gap, v, closing, self.pending, law)
        self.tick += 1
        self.pending = None
        return result


def outcome(track, fp, law, x, u, report, choice, vis):
    sim = budget.simulator()
    t = track[0]
    if len(t) != 2401 or not np.allclose(t, np.arange(len(t)) * 0.05, atol=1.0e-10, rtol=0):
        raise ValueError("Expected 120 seconds at 20 Hz")
    tick = alert.step("report_time", report)
    first, later = caps(fp, vis, choice)
    if not all(
        z.shape == x.shape == (200, 10) and np.all((z > 0) & (z <= fp["v0"])) for z in (first, later)
    ):
        raise ValueError("Invalid desired speeds")
    # Keep this instance private so the reference integrator never changes.
    spec = importlib.util.spec_from_file_location("forecast_replay", sim.D.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    if engine.S is not sim.S or engine.C is not sim.C:
        raise ValueError("Unknown driver model")
    update = Update(sim.S, tick, first, later)
    engine.S = SimpleNamespace(a_free=update.a_free, a_idm=update.a_idm)
    state = engine.simulate(
        track, fp, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=200
    )
    if update.tick != len(t) - 1 or update.pending is not None:
        raise ValueError("Incomplete updates")
    if sim.D.init_state_mismatch(state["init_aware"], x, track, fp["rvis"], law["L"]):
        raise ValueError("Initial gaps differ")
    first_hit = np.where(np.isfinite(state["t_crash"]), state["t_crash"], np.inf).min(axis=1)
    hit = np.isfinite(first_hit)
    if not np.array_equal(hit, state["collided"].any(axis=1)):
        raise ValueError("Missing contact times")
    before = None if tick is None else encode(first_hit <= tick / 20.0 + 1.0e-10)
    pos = state["traj"][159]
    if abs(pos[0] - 8.0) > 1.0e-10 or pos[1].shape != x.shape:
        raise ValueError("Missing travel sample")
    return dict(
        hit=encode(hit),
        by_report=before,
        first=encode(state["conflict"][:, 0]),
        meters=float(np.mean(pos[1] - x)),
    )


def replay(group, r):
    data = dict(group=group, **{k: r[k] for k in FIELDS})
    if not cohort.accepted(r):
        return data
    if r["report"] is not None and not 0 <= r["report"] < len(r["v"]):
        raise ValueError("Invalid first report")
    source = "PandaSet" if group == "transfer" else "nuScenes"
    vis = int(r["fog"][-2:])
    p, law, x, u = budget.population(source, vis)
    path = bias.path(r)
    for c in OPTIONS:
        data[c] = outcome(path, p, law, x, u, r["report"], c, vis)
    return data


def references(extra):
    primary = {case(r): r for r in alert.read() if r["batch"] == 0}
    with gzip.open(transfer.FILE, "rt") as handle:
        road = {case(r): r for r in map(json.loads, handle) if r["phase"] == "pcar"}
    thick = {case(r): r["advice"] for r in extra}
    joint = {(r["policy"], r["street"], r["fog"], r["seed"]): r for r in bias.read() if r["arm"] == "g8"}
    if list(map(len, (primary, road, thick, joint))) != [320, 220, 80, 320]:
        raise ValueError("Missing reference drives")
    return dict(realtime=primary, dense=thick, offline=joint, transfer=road)


def validate(row, r, refs):
    group = row["group"]
    if case(row) != case(r):
        raise ValueError("Mismatch between report and trajectory")
    success = cohort.accepted(r)
    if set(row) != set(FIELDS) | {"group"} | (set(OPTIONS) if success else set()):
        raise ValueError("Invalid arms or stopping outcome")
    ref = refs[group][case(r)[:-1] if group == "offline" else case(r)]
    if not success:
        if any(z in ref for z in ("g8", "start", "report_time")):
            raise ValueError("Unsuccessful approach had a replay")
        return
    for option in OPTIONS:
        y = row[option]
        if not 0 < y["meters"] < 100 or set(y) != {"hit", "first", "meters", "by_report"}:
            raise ValueError("Missing outcome or invalid displacement")
        decode(y["hit"])
        decode(y["first"])
        if row["report"] is not None:
            if np.any(decode(y["by_report"]) & ~decode(y["hit"])):
                raise ValueError("A contact disappeared")
        elif y["by_report"] is not None:
            raise ValueError("No report available")
    for choice in ERRORS:
        a, b = row[choice], row[choice + "_update"]
        if a["by_report"] != b["by_report"] or (row["report"] is None and a != b):
            raise ValueError("Correction influenced an earlier event")
    if group == "offline":
        for name in ("g8", *ERRORS):
            target = row["start" if name == "g8" else name]
            if (
                encode(~decode(target["hit"])) != ref[name]["contact_free"]
                or encode(~decode(target["first"])) != ref[name]["joint"]
            ):
                raise ValueError("Constant errors differ from the archived comparison")
    else:
        for key, mode in [("wait", "report_time"), ("start", "start")]:
            if row[key]["hit"] != ref[mode]["any_contact"] or row[key]["first"] != ref[mode]["immediate"]:
                raise ValueError("Disagreement with original advice timing")


def count(rows):
    eligible = [r for r in rows if "wait" in r]
    total = len(rows) * 200
    tab = dict(
        pairs=total,
        replays=200 * len(eligible),
        reported=200 * sum(r["report"] is not None for r in eligible),
    )
    for name in OPTIONS:
        lost = gained = contact = early = joint = 0
        for r in eligible:
            wait = int(r["wait"]["hit"], 16)
            hit = int(r[name]["hit"], 16)
            contact += hit.bit_count()
            if r["report"] is not None:
                early += int(r[name]["by_report"], 16).bit_count()
            gained += (wait & ~hit).bit_count()
            lost += (hit & ~wait).bit_count()
            joint += 200 - int(r[name]["first"], 16).bit_count()
        ok = tab["replays"] - contact
        tab[name] = dict(
            successes=ok,
            percent=100.0 * ok / total,
            contact=contact,
            by_report=early,
            gained=gained,
            lost=lost,
            change=100.0 * (gained - lost) / total,
            joint=joint,
            meters=float(np.mean([r[name]["meters"] for r in eligible])) if eligible else None,
        )
        if ok != tab["wait"]["successes"] + gained - lost:
            raise ValueError("Inconsistent transitions")
    return tab


def paired(rows, draws=10000):
    """Give equal weight to each approach. Resample roads and whole platoons."""
    if len(rows) != 320 or any(r["group"] != "realtime" for r in rows):
        raise ValueError("Use all primary approaches")
    groups = roads.units(cohort.NUSCENES, "log")[0]
    index = {street: i for i, g in enumerate(groups) for street in g}
    changes = np.zeros((len(groups), 200), int)
    denom = np.zeros(len(groups), int)
    for r in rows:
        i = index[r["street"]]
        denom[i] += 1
        if "wait" in r:
            changes[i] += decode(r["wait"]["hit"]).astype(int) - decode(r["high_update"]["hit"]).astype(
                int
            )
    if len(groups) != 6 or not np.all(denom > 0):
        raise ValueError("Missing linked streets")
    shifts = changes.sum(axis=1)
    p = np.mean([abs(np.dot(a, shifts)) >= abs(shifts.sum()) for a in product((-1, 1), repeat=6)])
    rng = np.random.default_rng(SEED)
    roads_draw = rng.multinomial(6, [1 / 6] * 6, size=draws)
    platoon_draw = rng.multinomial(200, [1 / 200] * 200, size=draws)
    values = (
        100.0 * np.sum((roads_draw @ changes) * platoon_draw, axis=1) / (200.0 * (roads_draw @ denom))
    )
    return dict(
        counts=shifts.tolist(),
        permutation=float(p),
        draws=draws,
        interval=np.percentile(values, [2.5, 97.5]).tolist(),
    )


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(line) for line in stream]


def report(rows, simulate=False):
    original = cohort.read()
    extra = dense.read()
    refs = references(extra)
    result = {}
    if len(rows) != 940:
        raise ValueError("Expected 940 approaches")
    for group, number in GROUPS.items():
        part = [r for r in rows if r["group"] == group]
        cases = {case(r): r for m in cohort.POLICIES for r in trials(group, original, m, extra)}
        if len(part) != 4 * number or {case(r) for r in part} != set(cases):
            raise ValueError("Inconsistent inventory")
        for row in part:
            r = cases[case(row)]
            validate(row, r, refs)
            if simulate:
                regenerated = replay(group, r)
                for c in OPTIONS if "wait" in row else ():
                    for metric in ("hit", "by_report", "first"):
                        if row[c][metric] != regenerated[c][metric]:
                            raise ValueError("Different replay events")
                    if abs(row[c]["meters"] - regenerated[c]["meters"]) > 1.0e-8:
                        raise ValueError("Different travel distance")
        stats = {m: count([r for r in part if r["policy"] == m]) for m in cohort.POLICIES}
        stats["all"] = count(part)
        if group == "realtime":
            stats["comparison"] = paired(part)
        stats["fog"] = {
            s: count([r for r in part if r["fog"] == s]) for s in sorted({r["fog"] for r in part})
        }
        result[group] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), indent=2, allow_nan=False))
