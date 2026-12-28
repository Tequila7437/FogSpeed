"""Repeat the equilibrium-start follower experiment on the released speed traces."""

import argparse
import csv
from pathlib import Path
from statistics import fmean
import sys

from .records import RESULTS, runs


def inputs():
    with (RESULTS / "followers.csv").open() as f:
        meta = {row["id"]: row for row in csv.DictReader(f)}
    selected = [(r, meta[r.id]) for r in runs() if r.id in meta]
    if len(selected) != 64 or len({r.street for r, _ in selected}) != 8:
        raise ValueError("Expected 64 leader trajectories on eight streets")
    return selected


def simulate(data):
    import numpy as np

    scripts = Path(__file__).resolve().parents[1] / "experiments/scripts"
    sys.path.insert(0, str(scripts))
    import wS9d_run as sim

    if (sim.C.TTC_STAR, sim.C.DRAC_STAR) != (1.5, 3.4):
        raise ValueError("Unexpected conflict criteria")
    pop = sim.make_pop(K=sim.C.K_PLATOON)
    for i, (run, info) in enumerate(data, 1):
        t = np.asarray([*run.times(), float(info["end_time"])])
        v = np.asarray([*run.speed, float(info["final_speed"])])
        leader = sim.S.leader_track(t, v, ext="hold")
        result = sim.run_one_d(
            {"name": run.id, "V": 20.0}, leader, 20.0, pop, dict(sim.CONFIGS_D["d_main"])
        )
        if result["CR"] != float(info["conflict_rate"]):
            raise ValueError(f"Unexpected conflict rate for drive {run.id}")
        if i % 8 == 0 or i == len(data):
            print(f"Verified {i}/{len(data)} leader trajectories", flush=True)


def report(data):
    for fog in ("S20", "LF20"):
        for arm in ("original", "layer"):
            rows = [float(d["conflict_rate"]) for r, d in data if r.fog == fog and r.arm == arm]
            if len(rows) != 16:
                raise ValueError("Missing street or seed")
            print(f"{fog:5} {arm:10} {fmean(rows):6.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="Recompute each recorded conflict rate")
    args = parser.parse_args()
    data = inputs()
    if args.simulate:
        simulate(data)
    report(data)
