"""Measure how conflicts cluster and how early speed advice changes platoon outcomes.

Run python -m fogspeed.headstart for counts and intervals. Use --simulate
to replay all the leader trajectories and compare each histogram.
"""

import argparse
from . import traffic_clock as tc
import gzip
import json
import numpy as np
from . import advisory as adv
from . import following as ff
from . import cohort as co
from . import roads
from .approach import start
from .traffic import simulator

RESULT = co.RESULTS / "headstart.jsonl.gz"
TIMES = (2, 5)
CONDITIONS = ("none", "first", "10", "20", "40", "early0", "early2", "early5")
LABELS = ("none", "first", "matched", "independent", "slowest", "early0", "early2", "early5")


def entry(visibility, seconds):
    _, law, _, _ = start(visibility)
    xx, vv, clock, risk = tc.prelude(visibility, seconds)
    spacing = np.column_stack([np.zeros(len(xx)), xx[:, :-1]]) - law["L"] - xx
    return dict(
        speed=float(vv.mean()),
        gap=float(spacing[:, 0].mean()),
        between=float(spacing[:, 1:].mean()),
        early_conflicts=int(risk.sum()),
        pending=int((clock[0] & (-clock[1] < start(visibility)[0]["tau"])).sum()),
    )


def histogram(hits):
    if hits.shape != (200, 10) or hits.dtype != np.bool_:
        raise ValueError("Expected 200 sets of ten flags")
    return np.bincount(hits.sum(axis=1), minlength=11).tolist()


def simulate(row, mode, ref):
    sim = simulator()
    vis = int(row["fog"].lstrip("SLF"))
    fp, law, x, v = start(vis)
    speeds = [*row["v"], row["final_speed"]]
    if speeds[-1] > 0:
        speeds.append(0.0)
    drive = sim.S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    if mode.startswith("early"):
        conflict, contact = tc.replay(drive, vis, int(mode[-1]))
        return dict(conflict=histogram(conflict), contact=histogram(contact))
    if mode != "none":
        value = int(mode) if mode.isdigit() else vis
        fp = adv.desired(fp, sim.C.v_safe_human(value), mode == "first")
    state = sim.D.simulate(drive, fp, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
    check = ff.collapse(state)
    if mode == str(vis):
        cr, ct = tc.replay(drive, vis, 0, True)
        if not np.array_equal(cr, state["conflict"]) or not np.array_equal(ct, state["collided"]):
            raise ValueError("The original and continuous implementations disagree on a reset")
    if ref[mode] != check:
        raise ValueError(("Platoon link count changed", mode, co.identity(row)))
    return dict(conflict=histogram(state["conflict"]), contact=histogram(state["collided"]))


def process(data, reference, policy):
    rows = ff.select(data, policy, "approach")
    ix = ff.to_index(reference)
    if len(ix) != 160:
        raise ValueError("Incomplete reference")
    for r in rows:
        if r["arm"] not in adv.ARMS:
            continue
        item = {k: r[k] for k in ff.FIELDS}
        side = ix[tuple(item.values())]
        if adv.accepted(r) != (side["none"] is not None):
            raise ValueError("Different stop condition")
        if side["none"] is not None:
            for mode in CONDITIONS:
                item[mode] = simulate(r, mode, side)
        yield item


def mixtures(item, event):
    """Weight integer histograms before forming rates."""
    if "none" not in item:
        if set(CONDITIONS).intersection(item):
            raise ValueError("Partial histogram")
        return np.zeros((len(LABELS), 11))
    q = {k: np.asarray(item[k][event]) for k in CONDITIONS}
    for x in q.values():
        if len(x) != 11 or x.sum() != 200 or not np.issubdtype(x.dtype, np.integer) or x.min() < 0:
            raise ValueError("Invalid multiplicity")
    return np.asarray(
        [
            q["none"],
            q["first"],
            q[item["fog"].lstrip("SLF")],
            (q["10"] + 2 * q["20"] + q["40"]) / 4,
            q["10"],
            q["early0"],
            q["early2"],
            q["early5"],
        ]
    )


def aggregate(rows):
    n = sum("none" in r for r in rows)
    out = dict(approaches=len(rows), stops=n)
    for event in ("conflict", "contact"):
        sums = np.sum([mixtures(r, event) for r in rows], axis=0)
        for k, h in zip(LABELS, sums):
            out.setdefault(k, {})[event] = dict(
                zero=float(h[0] / (200 * len(rows))),
                histogram=h.tolist(),
                vehicles=float(h @ np.arange(11) / (2000 * n)) if n else None,
                five_or_more=float(h[5:].sum() / (200 * n)) if n else None,
            )
    return out


def summarize(items, draws=10000):
    ix = ff.to_index(items)
    if len(ix) != 160 or len({r["policy"] for r in items}) != 1:
        raise ValueError("Expected both conditions for one policy")
    result = {}
    for arm in adv.ARMS:
        block = [r for r in items if r["arm"] == arm]
        z = aggregate(block)
        for v in adv.VISIBILITY:
            sub = [r for r in block if int(r["fog"].lstrip("SLF")) == v]
            if len(sub) != (40 if v == 20 else 20):
                raise ValueError("Missing visibility")
            z[str(v)] = aggregate(sub)
        clips = [[r for r in block if r["street"] == s] for s in co.NUSCENES]
        if any(len(d) != 8 for d in clips):
            raise ValueError("Incomplete streets")
        n = np.array([sum("none" in r for r in d) * 200 for d in clips])
        cubes = {
            e: np.array([sum(mixtures(r, e) for r in d) for d in clips]) for e in ("conflict", "contact")
        }
        for left, right in (
            ("independent", "matched"),
            ("matched", "early0"),
            ("early0", "early2"),
            ("early0", "early5"),
        ):
            a, b = LABELS.index(left), LABELS.index(right)
            y = cubes["conflict"]
            contrast = dict(zip(co.NUSCENES, (y[:, b, 0] - y[:, a, 0]) / 1600))
            delta = roads.sensitivity(contrast, "log", draws)
            for event, cube in cubes.items():
                for name, w in [("fraction", np.arange(11) / 10), ("multiple", np.arange(11) >= 5)]:
                    delta[event + "_" + name] = adv.exposure.pairs_ci(
                        n, cube[:, a] @ w, cube[:, b] @ w, co.NUSCENES, "log", draws
                    )
            z[left + "_to_" + right] = delta
        result[arm] = z
    return result


def read():
    with gzip.open(RESULT, "rt", encoding="utf-8") as f:
        return [json.loads(row) for row in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    opts = parser.parse_args()
    rows = read()
    if opts.simulate:
        data, ref = co.read(), adv.read()
        for m in co.POLICIES:
            got = process(data, [r for r in ref if r["policy"] == m], m)
            if ff.to_index(got) != ff.to_index([r for r in rows if r["policy"] == m]):
                raise ValueError(m)
        print(json.dumps({v: {t: entry(v, t) for t in (0, *TIMES)} for v in adv.VISIBILITY}, indent=2))
    print(
        json.dumps(
            {m: summarize([r for r in rows if r["policy"] == m]) for m in co.POLICIES},
            allow_nan=False,
            indent=2,
        )
    )
