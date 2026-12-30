"""Time of first contact relative to the first braking report.

Use python -m fogspeed.contact_curve to reconstruct the curves. Add --simulate
to derive event times from positions and speeds on the same 320 approaches.
"""

import argparse
import gzip
import json

import numpy as np

from . import alert as a, alert_times as timing

FILE = a.co.RESULTS / "contact_curve.jsonl.gz"
MODES = ("start", "report_time")


def events(path, position, length):
    """Compute the index and place of the first contact from bumper positions."""
    n = len(path[0][0])
    tick = np.full(n, -1, int)
    place = np.zeros(n, int)
    for j, (x, _) in enumerate(path, 1):
        gap = np.column_stack((position[j] - length - x[:, 0], x[:, :-1] - length - x[:, 1:]))
        touch = gap <= 1e-10
        new = (tick == -1) & touch.any(axis=1)
        if new.any():
            tick[new] = j
            place[new] = np.where(touch[new].sum(1) > 1, 11, 1 + touch[new].argmax(1))
    return tick, place


def trial(row, baseline):
    saved = {k: baseline[k] for k in a.KEYS}
    if row["report"] != baseline["report"] or any(row[k] != baseline[k] for k in a.ff.FIELDS):
        raise ValueError("Different driving records")
    if not a.pt.ba.b.accepted(row):
        if "start" in baseline:
            raise ValueError("Different stopping outcome")
        return saved
    sim = a.pt.ba.b.simulator()
    v = int(row["fog"][-2:])
    fp, law, x, u = a.pt.population(0, v)
    limit = a.pt.ba.parameters(fp, v, "ten")["v0"]
    speed = np.r_[row["v"], row["final_speed"], 0.0]
    track = sim.S.leader_track(np.arange(len(speed)) * 0.1, speed)
    report = a.step("report_time", row["report"])
    if report is None:
        raise ValueError("A qualifying stop needs a report to align the curves")
    for key in MODES:
        h, _, path = a.integrate(track, fp, law, x, u, limit, a.step(key, row["report"]), True)
        tick, pos = events(path, track[2], law["L"])
        if not np.array_equal(tick, timing.first_tick(path, track[2], law["L"])) or not np.array_equal(
            h, tick > 0
        ):
            raise ValueError("Contacts differ from trajectories")
        if a.bt.encode(h) != baseline[key]["any_contact"]:
            raise ValueError("Contacts differ from endpoint tests")
        saved[key] = [[int(j), int(tick[j] - report), int(pos[j])] for j in np.flatnonzero(h)]
        del path
    return saved


def analyze(items, reference, models):
    base = a.check(reference, 0, models)
    actual = a.ff.to_index(items)
    if actual.keys() != base.keys():
        raise ValueError("Incomplete event cohort")
    pairs = []
    for k, z in actual.items():
        row = base[k]
        if any(z[h] != row[h] for h in a.KEYS):
            raise ValueError("Mismatched reports")
        ok = "start" in row
        if set(z) != set(a.KEYS).union(MODES if ok else []):
            raise ValueError("Events require a qualifying stop")
        if not ok:
            continue
        for name in MODES:
            groups = [i for i, _, _ in z[name]]
            truth = np.flatnonzero(a.bt.decode(row[name]["any_contact"])).tolist()
            if groups != truth or any(
                not (0 < j <= 11 and 0 < t + 2 * z["report"] <= 2400) for i, t, j in z[name]
            ):
                raise ValueError("Invalid contact record")
        pairs.append(z)
    return pairs


def count(pairs):
    if not pairs:
        raise ValueError("No eligible approaches")
    n = 200 * len(pairs)
    times = {k: np.array([t for z in pairs for _, t, _ in z[k]], dtype=int) for k in MODES}
    at = np.unique(np.r_[times["start"], times["report_time"], 0])
    out = {"stops": len(pairs), "n": n, "tick": at.tolist()}
    for k in MODES:
        out[k] = np.searchsorted(np.sort(times[k]), at, side="right").tolist()
    changes = np.zeros(12, int)
    new, reverse = 0, 0
    for z in pairs:
        start = set(i for i, _, _ in z["start"])
        late = set(i for i, _, _ in z["report_time"])
        new += len(late - start)
        reverse += len(start - late)
        for i, t, j in z["report_time"]:
            if t <= 0 and i not in start:
                changes[j] += 1
    out.update(avoided=new, opposite=reverse, earlier_by_place=changes.tolist())
    return out


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(s) for s in f]


def curves():
    saved = [r for r in a.read() if r["batch"] == 0]
    pairs = analyze(read(), saved, a.co.POLICIES)
    return {
        "all": count(pairs),
        **{str(v): count([r for r in pairs if int(r["fog"][-2:]) == v]) for v in a.pt.VIS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    if parser.parse_args().simulate:
        records = a.co.read()
        reference = a.ff.to_index(r for r in a.read() if r["batch"] == 0)
        saved = a.ff.to_index(read())
        for m in a.co.POLICIES:
            for r in a.pt.runs(records, m):
                k = tuple(r[s] for s in a.ff.FIELDS)
                if trial(r, reference[k]) != saved[k]:
                    raise ValueError(k)
    for label, s in curves().items():
        print(label, s["n"], "replays")
        for k in MODES:
            print(k, s[k][s["tick"].index(0)], "at first report,", s[k][-1], "at the end")
        print("Contacts avoided by acting at the start", s["avoided"], "opposite", s["opposite"])
        print("Avoided contacts by position through the report", s["earlier_by_place"][1:])
