"""Reproduce the original 19-street analysis for Alpamayo 1.5.

The four-policy comparison uses one paired trace per street and rendering.
Run python -m fogspeed.risk for those results.

Run python -m fogspeed.platoons --simulate to check both terminal assumptions.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from statistics import fmean
import argparse
import gzip
import json
import numpy as np

from .records import RESULTS
from .traffic import simulator, paired

ARMS = ("original", "layer")
FOGS = ("S20", "LF20")


def read():
    with gzip.open(RESULTS / "platoons.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]


@lru_cache(None)
def population():
    return simulator().D.make_pop(K=200)


def simulate(row, key):
    if key not in ("hold", "leave"):
        raise ValueError("Use hold or leave")
    sim = simulator()
    v = np.asarray(row["v"])
    t = np.fromiter((0.1 for _ in v), dtype=float)
    t[0] = 0
    t = t.cumsum()
    if row["seed"] in ("N", "O"):
        keep = t < 12 - 1e-9
        t, v = t[keep], v[keep]
    track = sim.S.leader_track(t, v, ext="hold" if key == "hold" else "cut")
    out = sim.D.run_one_d(
        dict(name="leader", V=20), track, 20.0, population(), dict(sim.D.CONFIGS_D["d_main"])
    )
    assert out["t_warm"] == 100 and out["N_follow"] == 10 and out["K_plat"] == 200
    n = round(out["CR"] * 2000)
    assert n / 2000 == out["CR"]
    return n


def summarize(rows):
    by_street = defaultdict(dict)
    for row in rows:
        key = row["street"], row["fog"]
        field = row["arm"], row["seed"]
        assert field not in by_street[key] and row["fog"] in FOGS
        by_street[key][field] = row
    nusc = sorted({s for s, _ in by_street if s.startswith("scene-")})
    panda = sorted({s for s, _ in by_street if not s.startswith("scene-")})
    assert len(nusc) == 8 and len(panda) == 11

    def collect(fog, streets, seeds, ext):
        m = []
        for s in streets:
            data = by_street[s, fog]
            assert set(data) == set(product(ARMS, seeds))
            m.append([fmean(data[a, z][ext] for z in seeds) / 2000 for a in ARMS])
        return np.asarray(m)

    result = {}
    for fog in FOGS:
        result[fog] = {}
        for ext in ("hold", "leave"):
            x = collect(fog, nusc, "HJNO", ext)
            y = collect(fog, panda, "FG", ext)
            result[fog][ext] = paired([x, y])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args()
    rows = read()
    if args.simulate:
        for i, row in enumerate(rows, 1):
            for k in ("hold", "leave"):
                assert simulate(row, k) == row[k], (i, k)
            if i % 16 == 0 or i == len(rows):
                print("Checked", i, "of", len(rows), flush=True)
    print(json.dumps(summarize(rows), indent=2))
