"""Score a stopped-car approach and the response of the following platoon together.

Run python -m fogspeed.approach --simulate to recompute the recorded counts.
The simulator reuses the same 200 platoons for paired leader trajectories.
"""

import argparse
import csv
from functools import lru_cache
import gzip
import json
from math import comb
import numpy as np

from .records import RESULTS
from .traffic import simulator


def accepted(r):
    """Require a stop short of the target and no lateral failure or impact."""
    return (
        r["outcome"] not in ("collision_lead", "off_route", "collision_background")
        and r["signed"] is not None
        and r["signed"] > 0
        and r["gap"] >= 0.5
    )


@lru_cache(maxsize=3)
def start(visibility):
    sim = simulator()
    pop = sim.D.make_pop(K=200)
    fp = sim.S.follower_params(pop, visibility, dict(sim.D.CONFIGS_D["d_main"]))
    idm = dict(sim.C.IDM, T=pop["T"])
    spacing = idm["s0"] + fp["v0"] * pop["T"]
    pos, speed, check = sim.D.warmup(fp, idm, spacing, fp["v0"].copy())
    assert check["t_warm_run"] == 100
    return fp, idm, pos, speed


def evaluate(t, speed, visibility, rest=True):
    sim = simulator()
    assert len(t) == len(speed) and np.all(np.diff(t) > 0)
    assert np.isfinite(speed).all() and np.min(speed) >= 0
    if rest and speed[-1] > 0:
        t = [*t, t[-1] + 0.1]
        speed = [*speed, 0]
    track = sim.S.leader_track(t, speed)
    fp, idm, pos, vel = start(visibility)
    state = sim.D.simulate(track, fp, idm=idm, x_init=pos.copy(), v_init=vel.copy(), model="idm")
    hit = state["conflict"]
    assert hit.shape == (200, 10)
    assert not sim.D.init_state_mismatch(state["init_aware"], pos, track, fp["rvis"], idm["L"])
    return (int((~hit[:, 0]).sum()), int((~hit.any(axis=1)).sum()), int(hit.sum()))


def compute(r):
    if not accepted(r):
        return 0, 0, 0, 0
    v = r["v"]
    t = np.arange(len(v)) * 0.1
    assert v[0] == 10 and min(v[:-1]) < 0.5
    visibility = int(r["fog"].lstrip("SLF"))
    counts = evaluate(t, v, visibility)
    hold = evaluate(t, v, visibility, False) if v[-1] != 0 else counts
    return counts[:2] + hold[:2]


def summary(rows):
    arms = sorted({r["arm"] for r in rows})
    streets = sorted({r["street"] for r in rows})
    fogs = ("S10", "S20", "LF20", "LF40")
    expected = {(s, f, q) for s in streets for f in fogs for q in ("H", "J")}
    assert len(expected) == 80 and len(rows) == 80 * len(arms)
    data = {}
    for name in arms:
        group = [r for r in rows if r["arm"] == name]
        assert {(r["street"], r["fog"], r["seed"]) for r in group} == expected
        a = np.array(
            [
                [
                    [
                        [float(r[k]) for k in ("stop", "front", "first", "all", "first_hold", "all_hold")]
                        for r in group
                        if r["street"] == s and r["fog"] == f
                    ]
                    for f in fogs
                ]
                for s in streets
            ],
            dtype=float,
        )
        assert a.shape == (10, 4, 2, 6)
        assert (a[..., 3] <= a[..., 2]).all() and (a[..., 2] <= 200 * a[..., 1]).all()
        a[..., 2:] /= 200
        data[name] = a.mean(axis=2)
    rng = np.random.default_rng(20261214)
    draws = rng.integers(10, size=(10000, 10))

    def summarize(arr, diff=False):
        x = arr.mean(axis=1)
        m = x.mean(axis=0)
        boot = x[draws].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        d = dict(
            mean=m.tolist(),
            low=lo.tolist(),
            high=hi.tolist(),
            by_street=x.tolist(),
            by_fog=dict(zip(fogs, arr.mean(axis=0).tolist())),
        )
        if diff:
            u, v = int((x[:, 2] > 1e-12).sum()), int((x[:, 2] < -1e-12).sum())
            p = min(1.0, 2 * sum(comb(u + v, i) for i in range(min(u, v) + 1)) / 2 ** (u + v))
            omit = (x[:, 2].sum() - x[:, 2]) / 9
            d.update(higher=u, lower=v, p=p, leave_one_out=[float(omit.min()), float(omit.max())])
        return d

    comp = {name: summarize(data["layer"] - data[name], True) for name in ["original", "observer"]}
    a, b = sorted(comp, key=lambda k: comp[k]["p"])
    comp[a]["adjusted"] = min(1.0, 2 * comp[a]["p"])
    comp[b]["adjusted"] = max(comp[a]["adjusted"], comp[b]["p"])
    return dict(
        streets=streets,
        columns=["stop", "front", "first", "all", "first_hold", "all_hold"],
        estimates={k: summarize(x) for k, x in data.items()},
        differences=comp,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    with (RESULTS / "approach.csv").open() as f:
        table = list(csv.DictReader(f))
    if args.simulate:
        with gzip.open(RESULTS / "approach.jsonl.gz", "rt") as f:
            for i, (row, line) in enumerate(zip(table, f, strict=True), 1):
                r = json.loads(line)
                assert all(r[k] == row[k] for k in ("street", "fog", "seed", "arm"))
                assert int(accepted(r)) == int(row["front"])
                assert compute(r) == tuple(
                    int(row[k]) for k in ("first", "all", "first_hold", "all_hold")
                )
                if i % 40 == 0:
                    print("Verified", i, flush=True)
    print(json.dumps(summary(table), indent=2))


if __name__ == "__main__":
    main()
