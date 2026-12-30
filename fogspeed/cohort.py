"""Complete paired comparisons on the same streets, weather and starting conditions.

Run python -m fogspeed.cohort from the repository root. Each release table uses a
complete list of matched attempts. The street is the sampling unit.
"""

import argparse
from collections import defaultdict
import gzip
from itertools import product
import json
from math import comb, fsum
from statistics import median

import numpy as np

from .approach import accepted, compute
from .benchmark import NUSCENES, POLICIES, FOG, clear_gate, speed_events
from .control import braking_distance
from .records import RESULTS
from .traffic import track, simulator
from .platoons import population

PANDASET = ("021", "028", "033", "034", "038", "044", "053", "090", "095", "113", "124")
NINE = tuple(s for s in NUSCENES if s != "scene-0411")
EIGHT = tuple(s for s in NINE if s != "scene-0071")
STOP = ("S10", "S20", "LF20", "LF40")
TRANSFER = ("fog", "panda", "transfer", "conventional", "pcar", "ncar")
PAIRS = ("orig", "g8")
KEYS = ("street", "kind", "fog", "seed", "arm")
COMMON = {
    "clear": ("orig",),
    "fog": PAIRS,
    "fix": ("orig", "fixed"),
    "cross": PAIRS,
    "report": ("late1", "late2", "late3"),
    "delay": ("delay", "realtime", "tight"),
    "bias": ("low", "high", "higher"),
    "react": ("observer", "uncapped"),
    "simple": ("capclamp",),
    "parts": ("no_ramp", "no_observer", "combination"),
    "single": ("cap", "clamp", "capclamp"),
    "confirm": PAIRS,
    "restoration": ("dcp", "oracle", "e6"),
    "replicate": ("g8",),
    "conventional": PAIRS,
    "transfer": PAIRS,
    "panda": PAIRS,
    "psim": PAIRS,
    "ncar": PAIRS,
    "pcar": PAIRS,
}


def manifest(phase):
    """List eligible attempts without reference to outcome, image quality or model."""
    arms = COMMON[phase]
    if phase == "clear":
        yield from product(NUSCENES + PANDASET, ["nl"], ["clear"], "A", arms)
    elif phase == "fix":
        yield from product(NINE, ["nl"], FOG, "A", arms)
    elif phase in {"single", "confirm", "restoration", "psim"}:
        streets = PANDASET if phase == "psim" else NINE
        yield from product(streets, ["nl"], FOG, "FG", arms)
    elif phase in TRANSFER:
        streets = PANDASET if phase in {"fog", "panda", "pcar"} else NUSCENES
        kind = "st" if phase in {"pcar", "ncar"} else "nl"
        for f in FOG:
            if phase in ("panda", "transfer") and f not in FOG[3:]:
                continue
            if phase in ("fog", "conventional") and f not in FOG[:3]:
                continue
            yield from product(streets, [kind], [f], "K" if f.startswith("L") else "A", arms)
    else:
        for a in arms:
            tags = "LM" if phase == "replicate" else "HJ"
            if phase not in ("report", "delay") and a not in ("no_observer", "combination"):
                yield from product(NINE, ["nl"], FOG, tags, [a])
            yield from product(NUSCENES, ["st"], STOP, tags, [a])


def identity(row):
    return tuple(row[k] for k in KEYS)


def check(records, models=POLICIES, phases=None):
    grouped = defaultdict(set)
    for r in records:
        group = r["policy"], r["phase"]
        key = identity(r)
        if key in grouped[group]:
            raise ValueError(f"Duplicate attempt {group} {key}")
        grouped[group].add(key)
    if phases is None:
        phases = {p for m, p in grouped}
    if len(grouped) == 0 or set(grouped) != set(product(models, phases)):
        raise ValueError("Incomplete policy coverage")
    for (model, phase), cases in grouped.items():
        target = set(manifest(phase))
        if cases != target:
            raise ValueError(
                f"Incomplete list for {model} {phase}: {len(target - cases)} missing, "
                f"{len(cases - target)} unregistered"
            )
    return {p: len(grouped[models[0], p]) for p in sorted(phases)}


def stop_events(row):
    hit = row["outcome"] == "collision_lead"
    lateral = row["outcome"] in ("off_route", "collision_background")
    stop = not hit and row["signed"] is not None and row["signed"] > 0 and row["gap"] >= 0.5
    first = row["report"]
    margin = None if first is None else row["report_gap"] - braking_distance(row["v"][first])
    good = accepted(row)
    assert good == (stop and not lateral)
    visibility = int(row["fog"].lstrip("SLF"))
    near = good and row["gap"] <= min(20.0, 1.5 * 0.766 * visibility)
    return dict(
        collision=int(hit),
        stopped=int(stop),
        front=int(good),
        lateral=int(lateral),
        near=int(near),
        passed=int(not hit and not stop and row["min_signed"] < 0),
        negative=int(margin is not None and margin < 0),
        reported=int(first is not None),
        margin=margin,
        report_step=first,
        report_gap=row["report_gap"],
        report_speed=None if first is None else row["v"][first],
    )


def events(row):
    if row["phase"] == "clear":
        return {"eligible": int(clear_gate(row))}
    if row["kind"] == "st":
        v = stop_events(row)
        if "first_free" in row:
            assert 0 <= row["all_free"] <= row["first_free"] <= 200 * v["front"]
            v.update(
                joint=row["first_free"] / 200,
                joint_near=v["near"] * row["first_free"] / 200,
                platoon=row["all_free"] / 200,
                joint_hold=row["first_hold"] / 200,
            )
        return v
    x = speed_events(row, second=row["phase"] in TRANSFER)
    r = {k: int(v) for k, v in x.items()}
    if row["phase"] in TRANSFER:
        r["early_lateral"] = int(x["lateral"] and len(row["v"]) <= 120)
    return r


def joint(row):
    if row["kind"] != "st":
        raise ValueError("Joint success requires a stopped car")
    first, all_free, hold, _ = compute(dict(row, v=row["v"] + [row["final_speed"]]))
    return dict(first_free=first, all_free=all_free, first_hold=hold)


def followers(row):
    if row["kind"] != "nl" or row["fog"] not in ("S20", "LF20"):
        raise ValueError("The empty-street follower test uses 20 m visibility")
    if row["street"] not in EIGHT + PANDASET:
        raise ValueError("Street outside the follower test")
    sim = simulator()
    v = np.asarray(row["v"] + [row["final_speed"]], float)
    times = np.cumsum(np.r_[0.0, np.full(v.size - 1, 0.1)])
    counts = {}
    for variant in ("hold", "brake", "leave", "full"):
        if variant == "full" and len(v) <= 121:
            counts[variant] = counts["hold"]
        elif variant == "brake" and (len(v) > 121 or not events(row)["lateral"]):
            counts[variant] = counts["hold"]
        else:
            tr = track(sim, times, v, row["outcome"], variant)
            step = sim.D.run_one_d(
                dict(name="leader", V=20.0), tr, 20.0, population(), dict(sim.D.CONFIGS_D["d_main"])
            )
            assert (step["N_follow"], step["K_plat"], step["t_warm"]) == (10, 200, 100)
            count = round(step["CR"] * 2000)
            assert count / 2000 == step["CR"]
            counts[variant] = count
    return counts


def totals(rows):
    measured = [events(r) for r in rows]
    if not measured or any(set(r) != set(measured[0]) for r in measured):
        raise ValueError("Empty cohort or mixed outcome definitions")
    res = {"n": len(rows)}
    for col in measured[0]:
        vals = [v[col] for v in measured if v[col] is not None]
        if col in {"margin", "report_speed", "report_gap", "report_step"}:
            res[col] = median(vals) if vals else None
        elif col in {"joint", "joint_near", "joint_hold", "platoon"}:
            res[col] = fsum(vals) / len(rows)
        else:
            res[col] = sum(vals)
    return res


def paired(left, right, metric, seed=20261214, draws=10000):
    """Pair by street and condition. Resample whole streets within each dataset."""

    def value(row):
        if metric.startswith("rear_"):
            return row["followers"][metric[5:]] / 2000
        return events(row)[metric]

    def index(rows):
        pairs = {identity(r)[:-1]: value(r) for r in rows}
        if not pairs or len(pairs) != len(rows) or None in pairs.values():
            raise ValueError("Incomplete or duplicated observations")
        return pairs

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError("Unpaired conditions")
    blocks = defaultdict(list)
    for key in sorted(a):
        blocks[key[0]].append([float(a[key]), float(b[key])])
    rng = np.random.default_rng(seed)
    out = np.zeros((draws, 2))
    all_streets = []
    for cohort in (NUSCENES, PANDASET):
        batch = np.asarray([np.mean(blocks[s], axis=0) for s in cohort if s in blocks])
        n = len(batch)
        if n:
            out += batch[rng.integers(0, n, (draws, n))].sum(axis=1)
            all_streets.extend(batch.tolist())
    n = len(all_streets)
    assert n and n == len(blocks)
    out /= n
    d = np.asarray(all_streets)
    changes = d[:, 1] - d[:, 0]
    pos = int((changes > 1e-12).sum())
    neg = int((changes < -1e-12).sum())
    m = pos + neg
    p = min(1.0, 2 * sum(comb(m, i) for i in range(min(pos, neg) + 1)) / 2**m)
    intervals = np.percentile(np.c_[out, out[:, 1] - out[:, 0]], [2.5, 97.5], axis=0).T
    mu = d.mean(axis=0)
    return dict(
        streets=n,
        original=float(mu[0]),
        alternative=float(mu[1]),
        change=float(mu[1] - mu[0]),
        intervals=intervals.tolist(),
        lower=neg,
        higher=pos,
        equal=n - m,
        p=p,
        by_street=changes.tolist(),
        median_change=float(np.median(changes)),
        omit_largest=float(np.delete(changes, np.argmax(np.abs(changes))).mean()) if n > 1 else None,
    )


def read(file=None):
    path = RESULTS / "cohort.jsonl.gz" if file is None else file
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def summary(rows):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["policy"], r["phase"], r["kind"], r["arm"]].append(r)
    return {"/".join(key): totals(v) for key, v in sorted(blocks.items())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--simulate", action="store_true")
    args = cli.parse_args()
    data = read()
    print(json.dumps(check(data), indent=2))
    if args.simulate:
        for item in data:
            if "first_free" in item:
                assert all(item[k] == v for k, v in joint(item).items())
            if "followers" in item:
                assert followers(item) == item["followers"]
    print(json.dumps(summary(data), indent=2))
