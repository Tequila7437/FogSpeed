"""Locate a first conflict between the test vehicle and its immediate follower.

Run python -m fogspeed.sequence for the visibility timing experiment. Each paired
comparison uses the same street, fog, seed and follower draws in both conditions.
"""

from collections import Counter
import json
import numpy as np

from .approach import accepted, start
from .traffic import simulator


CATEGORIES = ("initial", "before_report", "from_report", "after_record", "no_report", "free")


def categories(ticks, report, last):
    """Map 0.05 s conflict ticks to the 0.1 s vehicle and report log."""
    ticks = np.asarray(ticks)
    if np.any(ticks < -1) or (report is not None and not 0 <= report <= last):
        raise ValueError("Inconsistent report times")
    tag = np.full(ticks.shape, 4 if report is None else 2, dtype=np.int8)
    if report is not None:
        tag[ticks < 2 * report] = 1
    tag[ticks > 2 * last] = 3
    tag[ticks == 0] = 0
    tag[ticks == -1] = 5
    return tag


def timing(row):
    if not accepted(row):
        raise ValueError("Conflict timing requires a successful stop")
    visibility = int(row["fog"].lstrip("SLF"))
    speed = list(row["v"])
    if "final_speed" in row:
        speed.append(row["final_speed"])
    last = len(speed) - 1
    if speed[-1] > 0:
        speed.append(0.0)
    sim = simulator()
    t = np.arange(len(speed)) * 0.1
    trace = sim.S.leader_track(t, speed)
    fp, idm, pos, vel = start(visibility)
    state = sim.D.simulate(
        trace, fp, idm=idm, x_init=pos.copy(), v_init=vel.copy(), model="idm", record_first=True
    )
    ticks = state["first_tick"]
    tag = categories(ticks, row["report"], last)
    assert len(ticks) == 200 and int((tag == 5).sum()) == row.get("first_free", row.get("first"))
    hits = state["collided"][:, 0]
    assert not np.any(hits & (tag == 5))
    return dict(tag=tag, impact=hits, first_tick=ticks)


def change(a, b):
    """Attribute net change to pairs with and without successful stops in both arms."""
    if not a.keys() == b.keys() or not a:
        raise ValueError("Incomplete condition pairs")
    shared = [k for k in a if a[k] is not None and b[k] is not None]
    cases = np.zeros((6, 6), dtype=np.int64)
    hits = np.zeros((2, 2), dtype=np.int64)
    for k in shared:
        left, right = a[k], b[k]
        np.add.at(cases, (left["tag"], right["tag"]), 1)
        np.add.at(hits, (left["impact"].astype(int), right["impact"].astype(int)), 1)
    assert cases.sum() == hits.sum() == len(shared) * 200
    lost = cases[-1, :-1]
    gained = cases[:-1, -1]

    def total(data):
        return sum(int((v["tag"] == 5).sum()) for v in data.values() if v is not None)

    diff = total(b) - total(a)
    shared_diff = int(gained.sum() - lost.sum())
    return dict(
        approaches=len(a),
        shared=len(shared),
        changes=cases.tolist(),
        impacts=hits.tolist(),
        lost=dict(zip(CATEGORIES[:-1], lost.tolist())),
        gained=dict(zip(CATEGORIES[:-1], gained.tolist())),
        difference=diff,
        shared_difference=shared_diff,
        composition=diff - shared_diff,
    )


def evaluate(rows):
    keys = ("street", "fog", "seed")
    arms = {}
    for row in rows:
        arm = row["arm"]
        if arm == "g8":
            arm = "layer"
        if arm not in ("layer", "late1", "late2", "late3") or row["kind"] != "st":
            continue
        group = arms.setdefault(arm, {})
        k = tuple(row[s] for s in keys)
        if k in group:
            raise ValueError("Duplicate approach")
        group[k] = timing(row) if accepted(row) else None
    out = {}
    if "layer" not in arms or len(arms["layer"]) != 80:
        raise ValueError("Missing reference")
    for name, group in arms.items():
        if name != "layer":
            out[name] = change(arms["layer"], group)
    return out


def from_cohort(rows, model):
    """Use the four matched groups with immediate and delayed visibility."""
    from . import cohort as co

    if model not in co.POLICIES:
        raise ValueError(model)
    chosen = [r for r in rows if r["policy"] == model and r["phase"] in ("cross", "report")]
    co.check(chosen, [model], ["cross", "report"])
    result = evaluate(chosen)
    if set(result) != {"late1", "late2", "late3"}:
        raise ValueError("Missing visibility timing")
    return result


if __name__ == "__main__":
    import argparse
    from . import cohort as co
    from .warnings import read

    parser = argparse.ArgumentParser()
    parser.add_argument("--matched", choices=[*co.POLICIES, "all"])
    args = parser.parse_args()
    if args.matched:
        rows = co.read()
        models = co.POLICIES if args.matched == "all" else [args.matched]
        value = {m: from_cohort(rows, m) for m in models}
    else:
        value = evaluate(read())
    print(json.dumps(value, indent=2))
