"""Speed advice on empty streets, using the same follower population as the conflict study.

Run python3 -m fogspeed.open_road to read the paired results. Add --simulate
to replay the traces. Use --policy to check one of the four policies.
"""

import argparse
import gzip
import json
from itertools import product
import numpy as np
from . import braking_advice as advice, cohort, common_window, following, roads
from .approach import start
from .traffic import simulator, track

FILE = cohort.RESULTS / "open_road.jsonl.gz"
STREETS = common_window.STREETS
MODES = ("hold", "brake", "common")
RULES = ("none", "ten")
EVENTS = ("conflict", "contact")
METRICS = ("conflict_rate", "platoon_contact_rate", "distance")
SOURCES = {"nuScenes": cohort.EIGHT, "PandaSet": cohort.PANDASET}


def select(records, policy):
    """Pair both leader configurations before choosing the common horizon."""
    phases = following.STAGES["empty"]
    pool = [r for r in records if r["policy"] == policy and r["phase"] in phases]
    cohort.check(pool, [policy], phases)
    rows = {(r["street"], r["fog"], r["arm"]): r for r in pool if r["street"] in STREETS}
    if rows.keys() != set(product(STREETS, cohort.FOG, cohort.PAIRS)):
        raise ValueError("Incomplete empty streets")
    for street, fog in product(STREETS, cohort.FOG):
        pair = [rows[street, fog, arm] for arm in cohort.PAIRS]
        if len({cohort.identity(r)[:-1] for r in pair}) != 1:
            raise ValueError("Different paired seeds")
        steps = common_window.trim(pair)
        for r in pair:
            yield r, steps


def encode(bits):
    """One ten-bit integer per platoon, nearest driver in the lowest bit."""
    if bits.shape != (200, 10) or bits.dtype != bool:
        raise ValueError("Expected 200 groups of ten binary outcomes")
    return (bits @ (1 << np.arange(10))).tolist()


def decode(codes):
    z = np.asarray(codes)
    if z.shape != (200,) or z.dtype.kind not in "iu" or np.any((z < 0) | (z >= 1024)):
        raise ValueError("Invalid event codes")
    return (z[:, None] & (1 << np.arange(10))) != 0


def measure(state, x, seconds):
    following.collapse(state)
    conflict, contact = state["conflict"], state["collided"]
    if np.any(contact & ~conflict) or not np.array_equal(contact, np.isfinite(state["impact"])):
        raise ValueError("Inconsistent contacts")
    tick = int(round(seconds * 20))
    if tick <= 0 or tick > len(state["traj"]):
        raise ValueError("Distance outside the observed window")
    time, pos, _, _ = state["traj"][tick - 1]
    if abs(time - seconds) > 1.0e-8 or pos.shape != x.shape or x.shape != (200, 10):
        raise ValueError("Incorrect time or population")
    delta = pos - x
    if not np.isfinite(delta).all() or np.any(delta < -1.0e-8):
        raise ValueError("Invalid travel distance")
    return dict(conflict=encode(conflict), contact=encode(contact), distance=delta.mean(1).tolist())


def simulate(r, steps):
    result = {k: r[k] for k in following.FIELDS}
    result["steps"] = steps
    vis = int(r["fog"].lstrip("SLF"))
    sim = simulator()
    fp, law, x, u = start(vis)
    params = {key: advice.parameters(fp, vis, key) for key in RULES}
    cap = advice.b.limit(vis, 10)
    if not np.array_equal(params["ten"]["v0"], np.minimum(fp["v0"], cap)):
        raise ValueError("Wrong speed limit")
    if any(params["ten"][k] is not fp[k] for k in fp if k != "v0"):
        raise ValueError("The advice changed driver parameters")
    v = np.asarray(r["v"] + [r["final_speed"]], float)
    t = np.cumsum(np.r_[0.0, np.full(v.size - 1, 0.1)])
    if not 0 < steps <= min(120, v.size - 1) or v[0] != 10:
        raise ValueError("Unexpected leader speed or duration")
    for mode in MODES:
        if mode == "common":
            lead = sim.S.leader_track(t[: steps + 1], v[: steps + 1], horizon=steps / 10.0)
            if len(lead[0]) != 2 * steps + 1:
                raise ValueError("Mismatched observation interval")
        else:
            if mode == "brake" and (len(v) > 121 or r["outcome"] not in sim.E.LAT):
                result[mode] = result["hold"]
                continue
            lead = track(sim, t, v, r["outcome"], mode)
        result[mode] = {}
        for key, p in params.items():
            state = sim.D.simulate(
                lead, p, idm=law, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=200
            )
            if sim.D.init_state_mismatch(state["init_aware"], x, lead, p["rvis"], law["L"]):
                raise ValueError("Inconsistent starting positions")
            result[mode][key] = measure(state, x, min(8.0, steps / 10.0) if mode == "common" else 8.0)
            del state
    return result


def validate(r, steps, z, reference):
    if steps != z["steps"] or any(r[k] != z[k] for k in following.FIELDS):
        raise ValueError("Results do not match the source record")
    for mode, key in product(MODES, RULES):
        arm = z[mode][key]
        conflicts, contacts = [decode(arm[field]) for field in EVENTS]
        if np.any(contacts & ~conflicts):
            raise ValueError("Missing conflict after contact")
        d = np.asarray(arm["distance"])
        if d.shape != (200,) or not np.isfinite(d).all() or d.min() < -1.0e-8:
            raise ValueError("Invalid displacement")
        if key == "none" and mode != "common" and r["fog"] in ("S20", "LF20"):
            if conflicts.sum() != r["followers"][mode]:
                raise ValueError("Original conflict count changed")
            if mode == "hold":
                original = reference["hold"]
                for a, event in zip((conflicts, contacts), EVENTS):
                    if a.sum(0).tolist() != original[event]:
                        raise ValueError("Follower positions changed")
                if int((~conflicts.any(1)).sum()) != original["all_free"]:
                    raise ValueError("Original platoon count changed")
        if mode == "common":
            for other in ("hold", "brake"):
                ext = z[other][key]
                if any(np.any(decode(arm[f]) & ~decode(ext[f])) for f in EVENTS):
                    raise ValueError("Common window includes an event after termination")
                if steps >= 80 and not np.allclose(d, ext["distance"], rtol=0, atol=1.0e-8):
                    raise ValueError("Continuation changed earlier travel")


def values(row, mode):
    """Rule by platoon by metric. Conflict is per driver, contact per platoon."""

    def arm(z):
        return np.stack(
            (decode(z["conflict"]).mean(1), np.asarray(z["contact"]) > 0, z["distance"]), axis=1
        )

    return np.stack([arm(row[mode][k]) for k in RULES])


def point(a):
    if a.ndim != 4 or a.shape[1:] != (2, 200, 3):
        raise ValueError("Incomplete pairs")
    obs = len(a) * 200
    x = a.mean((0, 2))
    res = {"platoons": obs, "drivers": 10 * obs}
    for k, v in zip(RULES, x):
        res[k] = dict(conflicts=round(v[0] * 10 * obs), contacts=round(v[1] * obs), meters=float(v[2]))
    res["change"] = dict(zip(METRICS, (x[1] - x[0]).tolist()))
    return res


def uncertainty(delta, draws):
    """Pair both rules in each draw. Use each resampled platoon on every road."""
    if delta.shape != (len(STREETS), 200, 3):
        raise ValueError("Missing street or platoon")
    weights, groups = roads.draw_sums(STREETS, "session", draws, seed=2026123008)
    rng = np.random.default_rng(2026123009)
    teams = rng.multinomial(200, np.full(200, 0.005), size=draws) / 200.0
    weights = weights.astype(float)
    for source in SOURCES.values():
        mask = np.array([s in source for s in STREETS])
        subset = weights[:, mask]
        weights[:, mask] = mask.mean() * subset / subset.sum(1, keepdims=True)
    intervals = {}
    for j, metric in enumerate(METRICS):
        trial = ((weights @ delta[:, :, j]) * teams).sum(1)
        intervals[metric] = np.percentile(trial, [2.5, 97.5]).tolist()
    return {"blocks": groups, "draws": draws, "intervals": intervals}


def constant_speed(vis):
    """Hold the leader at 10 m/s for 120 seconds with the original starting gaps."""
    if vis not in (10, 20, 40):
        raise ValueError("Unknown test visibility")
    sim = simulator()
    lead = sim.S.leader_track([0.0, 120.0], [10.0, 10.0])
    if not np.allclose(lead[2], lead[0] * 10):
        raise ValueError("Incorrect constant speed")
    fp, law, x, u = start(vis)
    result = {}
    for key in RULES:
        p = advice.parameters(fp, vis, key)
        state = sim.D.simulate(lead, p, idm=law, x_init=x.copy(), v_init=u.copy(), keep_traj=200)
        result[key] = measure(state, x, 8.0)
        del state
    return point(values({"hold": result}, "hold")[None, :])


def paired_checks(delta, draws):
    """Changes by linked road group. Negative values indicate lower rates or less travel."""
    from .steering_groups import sign_test

    result = uncertainty(delta, draws)
    changes = delta.mean(1)
    diagnostics = {}
    for j, metric in enumerate(METRICS):
        street = changes[:, j]
        grouped = []
        omitted = []
        for group in result["blocks"]:
            use = np.array([s in group for s in STREETS])
            grouped.append(float(street[use].mean()))
            omitted.append(float(street[~use].mean()))
        diagnostics[metric] = dict(
            group_changes=grouped,
            median=float(np.median(grouped)),
            signs=[
                sum(v < 0 for v in grouped),
                sum(v == 0 for v in grouped),
                sum(v > 0 for v in grouped),
            ],
            p=sign_test(grouped),
            omitted=[min(omitted), max(omitted)],
        )
    result["groups"] = diagnostics
    return result


def sensitivity(rows, draws=10000):
    """Hold the vehicle speed fixed, then vary the observation window for recorded drives."""
    pool = {(r["street"], r["policy"], r["fog"], r["arm"]): r for r in rows}
    if len(pool) != len(rows) or pool.keys() != set(
        product(STREETS, cohort.POLICIES, cohort.FOG, cohort.PAIRS)
    ):
        raise ValueError("The sensitivity check requires all four policies")
    result = {"constant": {str(v): constant_speed(v) for v in (10, 20, 40)}, "recorded": {}}
    for fog, mode in product(cohort.FOG, MODES):
        group = [values(pool[s, m, fog, "g8"], mode) for s, m in product(STREETS, cohort.POLICIES)]
        a = np.stack(group).reshape(len(STREETS), len(cohort.POLICIES), 2, 200, 3)
        delta = (a[:, :, 1] - a[:, :, 0]).mean(1)
        result["recorded"][fog + "/" + mode] = paired_checks(delta, draws)
    return result


def summary(rows, models=cohort.POLICIES, draws=10000):
    index = {(z["street"], z["policy"], z["fog"], z["arm"]): z for z in rows}
    if len(index) != len(rows) or index.keys() != set(product(STREETS, models, cohort.FOG, cohort.PAIRS)):
        raise ValueError("Missing or repeated traces")
    answer = {}
    for fog, arm, mode in product(cohort.FOG, cohort.PAIRS, MODES):
        stack = [values(index[s, m, fog, arm], mode) for s, m in product(STREETS, models)]
        a = np.stack(stack).reshape(len(STREETS), len(models), 2, 200, 3)
        by_site = {
            d: point(np.vstack([a[STREETS.index(s)] for s in streets])) for d, streets in SOURCES.items()
        }
        part = dict(
            overall=point(np.stack(stack)),
            datasets=by_site,
            policies={m: point(a[:, j]) for j, m in enumerate(models)},
        )
        if mode == "common":
            n = np.array([index[s, m, fog, arm]["steps"] for s, m in product(STREETS, models)])
            part["window_seconds"] = [n.min() / 10.0, np.median(n) / 10.0, n.max() / 10.0]
            part["through_8s"] = point(np.stack(stack)[n >= 80]) if np.any(n >= 80) else None
        if (fog, arm, mode) == ("LF20", "g8", "hold"):
            part["uncertainty"] = uncertainty((a[:, :, 1] - a[:, :, 0]).mean(1), draws)
        answer["/".join((fog, arm, mode))] = part
    return answer


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(l) for l in f]


def compare(saved, new):
    for mode, rule in product(MODES, RULES):
        x, y = saved[mode][rule], new[mode][rule]
        if not all(x[k] == y[k] for k in EVENTS):
            raise ValueError("Different events on replay")
        if not np.allclose(x["distance"], y["distance"], rtol=0, atol=1.0e-8):
            raise ValueError("Different distance on replay")


def report(data, models=cohort.POLICIES, replay=False):
    records = cohort.read()
    saved = following.to_index(z for z in data if z["policy"] in models)
    original = following.to_index(following.read())
    rows = []
    for m in models:
        for r, n in select(records, m):
            key = tuple(r[k] for k in following.FIELDS)
            row = saved[key]
            validate(r, n, row, original.get(key))
            if replay:
                compare(row, simulate(r, n))
            rows.append(row)
    if len(rows) != len(saved):
        raise ValueError("Unexpected records")
    return summary(rows, models)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--policy", choices=cohort.POLICIES)
    cli.add_argument("--simulate", action="store_true")
    cli.add_argument("--sensitivity", action="store_true")
    args = cli.parse_args()
    choice = [args.policy] if args.policy else cohort.POLICIES
    if args.sensitivity and (args.policy or args.simulate):
        cli.error("Use --sensitivity alone")
    result = sensitivity(read()) if args.sensitivity else report(read(), choice, args.simulate)
    print(json.dumps(result, indent=2, allow_nan=False))
