"""Sensitivity to the car-following law, starting gaps and conflict thresholds.

Run python -m fogspeed.following_law. Add --simulate to regenerate the traffic
outcomes. Each paired comparison uses the same drivers in the same order.
"""

import argparse
from functools import lru_cache
import gzip
import importlib.util
import json
import math
from types import SimpleNamespace

import numpy as np

from . import budget, cohort, equal_speed, following, roads
from .traffic import simulator, track

PATH = cohort.RESULTS / "following_law.jsonl.gz"
THRESHOLDS = ((1.5, 3.4), (1.0, 3.4), (2.0, 3.4), (3.0, 3.4), (1.5, 3.0), (1.5, 4.0))
LAWS = ("standard", "same_start", "equilibrium")
CONFIGS = ("orig", "g8", "late2")
TESTS = ("empty", "approach", "nuScenes", "PandaSet")


def improved(gap, speed, closing, desired, params):
    """Treiber and Kesting, Traffic Flow Dynamics, equations 11.22 to 11.24."""
    a, b, delta = (params[k] for k in ("a", "b", "delta"))
    dynamic = speed * params["T"] + speed * closing / (2 * math.sqrt(a * b))
    ratio = (params["s0"] + np.maximum(dynamic, 0.0)) / np.maximum(gap, 0.001)
    below = speed <= desired
    free = np.where(
        below,
        a * (1.0 - (speed / desired) ** delta),
        -b * (1.0 - (desired / np.maximum(speed, 1e-9)) ** (a * delta / b)),
    )
    approach = a * (1.0 - ratio**2)
    exponent = np.divide(2 * a, free, out=np.zeros_like(free), where=free > 0)
    relaxed = free * (1.0 - np.minimum(ratio, 1.0) ** exponent)
    return np.where(below, np.where(ratio >= 1.0, approach, relaxed), free + np.minimum(approach, 0.0))


@lru_cache(None)
def engine():
    """Bind the alternative response in a private instance of the same integrator."""
    sim = simulator()
    spec = importlib.util.spec_from_file_location("platoon_response", sim.D.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.S is not sim.S or module.C is not sim.C:
        raise ValueError("Unexpected traffic model")
    module.S = SimpleNamespace(a_free=sim.S.a_free, a_idm=improved)
    return module


@lru_cache(None)
def initial(source, visibility, law):
    if law not in LAWS:
        raise ValueError(law)
    fp, model, x, v = budget.population(source, visibility)
    if law == "equilibrium":
        gaps = model["s0"] + model["T"] * fp["v0"]
        x, v, diagnostics = engine().warmup(fp, model, gaps, fp["v0"].copy())
        if (
            diagnostics["n_warm_crash"]
            or diagnostics["n_warm_lead_crash"]
            or diagnostics["t_warm_run"] != 100.0
        ):
            raise ValueError("Failed equilibrium start")
    return fp, model, x, v


def score(state):
    """Numbers of conflicts for the first driver and for all followers."""
    impact = state["collided"]
    if impact.shape != (200, 10) or not np.array_equal(impact, np.isfinite(state["impact"])):
        raise ValueError("Invalid number of followers or contact count")
    counts = []
    for i, (time, braking) in enumerate(THRESHOLDS):
        hit = (state["min_ttc"] < time) | (state["max_drac"] > braking) | impact
        if i == 0 and not np.array_equal(hit, state["conflict"]):
            raise ValueError("Reference conflicts changed")
        counts.append([int(hit[:, 0].sum()), int(hit.sum())])
    return dict(
        counts=counts,
        contacts=[int(impact[:, 0].sum()), int(impact.sum())],
        free=int((~state["conflict"].any(1)).sum()),
        no_contact=int((~impact.any(1)).sum()),
    )


def lead_path(r):
    sim = simulator()
    speed = np.array([*r["v"], r["final_speed"]], float)
    if r["kind"] == "st":
        t = np.arange(len(speed)) * 0.1
        if speed[-1] > 0:
            speed = np.r_[speed, 0.0]
            t = np.r_[t, t[-1] + 0.1]
        return sim.S.leader_track(t, speed)
    if r["kind"] != "nl":
        raise ValueError("Unknown approach")
    t = np.cumsum(np.r_[0.0, np.full(len(speed) - 1, 0.1)])
    return track(sim, t, speed, r["outcome"], "hold")


def simulate(row, source, law, advice=None, keep=0):
    v = int(row["fog"].lstrip("SLF"))
    fp, model, x, u = initial(source, v, law)
    if advice == "fixed":
        fp = dict(fp, v0=equal_speed.fixed(fp["v0"], source))
    elif advice in ("single", "platoon"):
        fp = budget.ad.desired(fp, budget.limit(v, 1 if advice == "single" else 10))
    elif advice is not None:
        raise ValueError(advice)
    sim = simulator().D if law == "standard" else engine()
    path = lead_path(row)
    state = sim.simulate(path, fp, idm=model, x_init=x.copy(), v_init=u.copy(), keep_traj=keep)
    if sim.init_state_mismatch(state["init_aware"], x, path, fp["rvis"], model["L"]):
        raise ValueError("Inconsistent starting positions")
    return state


def selection(drives, policy, test):
    if test in budget.STREETS:
        return budget.group(drives, test, policy)
    rows = following.select(drives, policy, test)
    return [r for r in rows if r["arm"] in CONFIGS]


def replay(drives, policy, test):
    for r in selection(drives, policy, test):
        out = {f: r[f] for f in following.FIELDS}
        out["test"] = test
        if r["kind"] == "nl" or cohort.accepted(r):
            if test in budget.STREETS:
                out["no_contact"] = {
                    a: score(simulate(r, test, "equilibrium", a))["no_contact"]
                    for a in ("single", "platoon", "fixed")
                }
            else:
                out["law"] = {}
                for mode in LAWS:
                    rec = score(simulate(r, "nuScenes", mode))
                    if mode == "standard":
                        first, total = rec["counts"][0]
                        if r["kind"] == "nl" and total != r["followers"]["hold"]:
                            raise ValueError("Different original empty-road conflict rate")
                        if r["kind"] == "st" and (200 - first, rec["free"]) != (
                            r["first_free"],
                            r["all_free"],
                        ):
                            raise ValueError("Different original approach outcomes")
                    out["law"][mode] = rec
        yield out


def by_street(entries, draws):
    totals = {}
    for s, a, b in entries:
        totals.setdefault(s, []).append([a, b])
    if not totals or len({len(g) for g in totals.values()}) != 1:
        raise ValueError("Unbalanced scenes")
    effects = {s: float(np.mean([b - a for a, b in g])) for s, g in totals.items()}
    stats = roads.sensitivity(effects, "log", draws)
    left, right = np.mean([r[1:] for r in entries], axis=0)
    if not np.isclose(stats["change"], right - left, atol=1e-12):
        raise ValueError("Unmatched difference")
    return dict(stats, left=float(left), right=float(right))


def comparison(rows, test, law, cut, arms, draws):
    from .exposure import pairs_ci

    def side(a):
        subset = [r for r in rows if r["arm"] == a]
        return {(r["street"], r["fog"], r["seed"]): r for r in subset}

    left, right = map(side, arms)
    if left.keys() != right.keys() or len(left) != (19 if test == "empty" else 80):
        raise ValueError("Missing test conditions")
    data = []
    common = np.zeros((3, len(cohort.NUSCENES)))
    for k, r in left.items():
        both = (r, right[k])
        if test == "empty":
            data.append((k[0], *(e["law"][law]["counts"][cut][1] / 2000 for e in both)))
        else:
            hits = [e["law"][law]["counts"][cut][0] if "law" in e else None for e in both]
            data.append((k[0], *(0.0 if x is None else (200 - x) / 200 for x in hits)))
            if None not in hits:
                common[:, cohort.NUSCENES.index(k[0])] += [200, *hits]
    result = by_street(data, draws)
    if test == "approach":
        result["conditional"] = pairs_ci(*common, list(cohort.NUSCENES), "log", draws)
    return result


def compare(rows, test, draws=10000):
    if len({r["policy"] for r in rows}) != 1 or {r["test"] for r in rows} != {test}:
        raise ValueError("Mixing scenarios")
    following.to_index(rows)
    if test in budget.STREETS:
        result = {}
        for name in ("single", "fixed"):
            data = []
            for r in rows:
                w = r.get("no_contact", {"platoon": 0, name: 0})
                data.append((r["street"], w[name] / 200, w["platoon"] / 200))
            result[name] = by_street(data, draws)
        return result
    contrasts = (("orig", "g8"), ("g8", "late2")) if test == "approach" else (("orig", "g8"),)
    output = {}
    for arms in contrasts:
        groups = (
            [
                ("S20", [r for r in rows if r["fog"] == "S20"]),
                ("LF20", [r for r in rows if r["fog"] == "LF20"]),
            ]
            if test == "empty"
            else [("/".join(arms), rows)]
        )
        for name, group in groups:
            output[name] = {
                law: [comparison(group, test, law, i, arms, draws) for i in range(len(THRESHOLDS))]
                for law in LAWS
            }
    return output


def read():
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def validate(runs, rows, model, test):
    ref = following.to_index(selection(runs, model, test))
    obs = following.to_index(rows)
    if ref.keys() != obs.keys() or {r["test"] for r in rows} != {test}:
        raise ValueError("Rows differ from matched drives")
    for k, r in ref.items():
        q = obs[k]
        if r["kind"] == "st" and not cohort.accepted(r):
            if "law" in q or "no_contact" in q:
                raise ValueError("An unsuccessful approach cannot qualify")
            continue
        if test in budget.STREETS:
            scores = q["no_contact"]
            if set(scores) != {"single", "platoon", "fixed"} or any(
                not 0 <= x <= 200 for x in scores.values()
            ):
                raise ValueError("Invalid contact-free counts")
            continue
        if set(q["law"]) != set(LAWS):
            raise ValueError("Incomplete car-following conditions")
        for profile in q["law"].values():
            conflict = np.array(profile["counts"])
            if conflict.shape != (6, 2) or not np.all(conflict >= np.array(profile["contacts"])):
                raise ValueError("Contact must count as a conflict")
            if (
                np.any(np.diff(conflict[[1, 0, 2, 3]], axis=0) < 0)
                or np.any(np.diff(conflict[[5, 0, 4]], axis=0) < 0)
                or np.any(conflict[:, 0] > conflict[:, 1])
                or np.any(conflict > [200, 2000])
            ):
                raise ValueError("Invalid conflict thresholds")
        main = q["law"]["standard"]
        if r["kind"] == "nl" and main["counts"][0][1] != r["followers"]["hold"]:
            raise ValueError("Inconsistent following rates")
        if r["kind"] == "st" and (
            main["counts"][0][0] + r["first_free"] != 200 or main["free"] != r["all_free"]
        ):
            raise ValueError("Inconsistent joint outcomes")
    return len(obs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--simulate", action="store_true")
    args = cli.parse_args()
    drives = cohort.read()
    data = read()
    results = {}
    count = 0
    for m in cohort.POLICIES:
        results[m] = {}
        for test in TESTS:
            part = [r for r in data if r["policy"] == m and r["test"] == test]
            count += validate(drives, part, m, test)
            if args.simulate and following.to_index(part) != following.to_index(replay(drives, m, test)):
                raise ValueError("Different car-following outcomes")
            results[m][test] = compare(part, test)
    if len(data) != count:
        raise ValueError("Unknown case")
    print(json.dumps(dict(thresholds=THRESHOLDS, results=results), allow_nan=False, indent=2))
