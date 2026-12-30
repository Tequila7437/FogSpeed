"""Reproduce paired follower conflicts from the UniAD and LTF driving traces."""

import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

from .records import RESULTS, runs

VARIANTS = ("hold", "leave", "brake", "full")
ARMS = {"original": "layer", "distilled": "distilled_layer"}


def simulator():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
    import wS9h_run as sim

    c = sim.C
    assert (c.K_PLATOON, c.N_FOLLOW, c.DT, c.HORIZON) == (200, 10, 0.05, 120)
    assert (c.TTC_STAR, c.DRAC_STAR, sim.D.T_WARM, sim.BRAKE) == (1.5, 3.4, 100, 8)
    return sim


def pairs():
    streets = set(simulator().B9.EMPTY8)
    rows = {}
    for r in runs():
        if not r.empty or r.policy not in ("ltf", "uniad"):
            continue
        if r.suite in ("originals", "transfer_nuscenes"):
            if r.street not in streets or r.fog != "S20" or r.seed != "A":
                continue
            dataset = "nuScenes"
        elif (r.suite, r.fog, r.seed) in (
            ("transfer_panda", "S20", "A"),
            ("transfer_calibrated", "LF20", "K"),
        ):
            dataset = "PandaSet"
        else:
            continue
        key = r.policy, r.fog, dataset, r.street, r.seed
        group = rows.setdefault(key, {})
        if r.arm in group:
            raise ValueError(f"Duplicate arm {r.id}")
        group[r.arm] = r
    result = []
    for (policy, fog, dataset, street, seed), group in sorted(rows.items()):
        expected = ["original"]
        if dataset == "PandaSet" and (fog == "LF20" or policy == "ltf"):
            expected.append("distilled")
        assert set(group) == set(expected + [ARMS[arm] for arm in expected])
        for arm in expected:
            left, right = group[arm], group[ARMS[arm]]
            assert left.pair == right.pair and left.dt == right.dt == 0.1
            assert left.speed[0] == right.speed[0] == 10
            result.append((policy, fog, dataset, arm, left, right))
    assert len(result) == 93
    assert len({r.id for item in result for r in item[-2:]}) == 186
    return result


def track(sim, t, v, outcome, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant != "full":
        keep = t <= 12.0 + 1e-9
        if keep.all() and variant == "brake":
            t, v = sim.crash_stop(t, v, outcome)
        else:
            t, v = t[keep], v[keep]
    return sim.S.leader_track(t, v, ext="cut" if variant == "leave" else "hold")


def measure(sim, population, run, info):
    t = np.asarray([*run.times(), float(info["end_time"])])
    v = np.asarray([*run.speed, float(info["final_speed"])])
    assert np.allclose(np.diff(t), run.dt, rtol=0, atol=1e-9)
    assert np.isfinite(v).all() and v.min() >= 0
    results = {}
    for variant in VARIANTS:
        if variant == "brake" and (not run.lateral or t[-1] > 12.0 + 1e-9):
            results[variant] = results["hold"]
            continue
        if variant == "full" and t[-1] <= 12.0 + 1e-9:
            results[variant] = results["hold"]
            continue
        leader = track(sim, t, v, run.outcome, variant)
        result = sim.D.run_one_d(
            {"name": run.id, "V": 20.0}, leader, 20.0, population, dict(sim.D.CONFIGS_D["d_main"])
        )
        assert (result["K_plat"], result["N_follow"], result["t_warm"]) == (200, 10, 100)
        count = round(2000 * result["CR"])
        assert count / 2000 == result["CR"] and 0 <= count <= 2000
        results[variant] = count
    return results


def paired(groups):
    rng = np.random.default_rng(20261214)
    n = sum(map(len, groups))
    samples = np.zeros((10000, 2))
    for group in groups:
        samples += group[rng.integers(0, len(group), (10000, len(group)))].sum(axis=1)
    data = np.vstack(groups)
    baseline, layer = data.mean(axis=0)
    differences = data[:, 1] - data[:, 0]
    lo, hi = np.percentile((samples[:, 1] - samples[:, 0]) / n, [2.5, 97.5])
    less, more = int((differences < 0).sum()), int((differences > 0).sum())
    m = less + more
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(less, more) + 1)) / 2**m)
    return dict(
        streets=n,
        baseline=float(baseline),
        layer=float(layer),
        change=float(layer - baseline),
        ci95=[float(lo), float(hi)],
        lower=less,
        higher=more,
        p=p,
        omit_best=float(np.sort(differences)[1:].mean()),
    )


def summarize(data, records):
    table = {}
    primary = []
    for policy, fog, arm in sorted({(s, f, a) for s, f, _, a, _, _ in data}):
        selected = [
            (d, left, right) for s, f, d, a, left, right in data if (s, f, a) == (policy, fog, arm)
        ]
        strata = [d for d in ("nuScenes", "PandaSet") if any(r[0] == d for r in selected)]
        for label in strata + (["combined"] if len(strata) > 1 else []):
            chosen = [item for item in selected if label in ("combined", item[0])]
            key = "/".join([policy, fog, arm, label])
            row = table[key] = {}
            row["lateral_12s"] = [
                sum(r[i].lateral and float(records[r[i].id]["end_time"]) <= 12 + 1e-9 for r in chosen)
                for i in (1, 2)
            ]
            for variant in VARIANTS:
                groups = []
                for dataset in strata:
                    group = [
                        [int(records[x.id][variant]) for x in (left, right)]
                        for d, left, right in chosen
                        if d == dataset
                    ]
                    if group:
                        assert len(group) == (8 if dataset == "nuScenes" else 11)
                        groups.append(np.asarray(group, float) / 2000)
                row[variant] = paired(groups)
            if arm == "original" and label == ("combined" if fog == "S20" else "PandaSet"):
                primary.append(row["hold"])
    assert len(primary) == 4
    adjusted = 0.0
    for i, row in enumerate(sorted(primary, key=lambda x: x["p"])):
        adjusted = min(1.0, max(adjusted, (len(primary) - i) * row["p"]))
        row["holm"] = adjusted
    return table


def read():
    with (RESULTS / "traffic.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    records = {r["id"]: r for r in rows}
    assert len(rows) == len(records) == 186
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="Recompute all platoons")
    args = parser.parse_args()
    records, data = read(), pairs()
    if args.simulate:
        sim = simulator()
        population = sim.D.make_pop(K=sim.C.K_PLATOON)
        for i, (*_, left, right) in enumerate(data, 1):
            for run in (left, right):
                row = records[run.id]
                assert measure(sim, population, run, row) == {v: int(row[v]) for v in VARIANTS}
            if i % 10 == 0 or i == len(data):
                print(f"Verified {i}/{len(data)} pairs", flush=True)
    for key, row in summarize(data, records).items():
        print(key)
        for name in VARIANTS:
            s = row[name]
            print(
                f"  {name:6s} {s['baseline']:.2%} to {s['layer']:.2%}, "
                f"change {s['change'] * 100:+.2f} points, "
                f"95% CI [{s['ci95'][0] * 100:+.2f}, {s['ci95'][1] * 100:+.2f}]"
            )


if __name__ == "__main__":
    main()
