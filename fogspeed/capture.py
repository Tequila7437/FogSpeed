"""When does the camera capture the image that triggers the first report?

Keep the test vehicle's trajectory fixed. Move only the time when followers
act on speed advice. Run python -m fogspeed.capture for the counts and
append --simulate to repeat all 320 approaches.
"""

import argparse
import gzip
import json

import numpy as np

from . import alert as a, contact_curve as c

FILE = a.co.RESULTS / "capture.jsonl.gz"
LAGS = {"image": 0, "image_plus_3": 3}
MODES = ("start", *LAGS, "report_time")


def trigger(report, lag):
    if type(lag) is not int or lag not in (0, 3, 7):
        raise ValueError("Expected a processing delay of 0, 3 or 7 control steps")
    if report is None:
        return None
    if type(report) is not int or report < 7 or (report - 7) % 5:
        raise ValueError("The source image must lie on the 2 Hz camera grid")
    return 2 * (report - 7 + lag)


def trial(r, base):
    if r["arm"] != "tight" or r["phase"] != "delay" or base["batch"] != 0:
        raise ValueError("Use real-time observations with a waypoint limit")
    if any(r[k] != base[k] for k in (*a.ff.FIELDS, "report")):
        raise ValueError("Different trajectory")
    out = {k: base[k] for k in a.KEYS}
    if a.pt.ba.b.accepted(r) != ("start" in base):
        raise ValueError("Different stopping outcome")
    if "start" not in base:
        return out
    vis = int(r["fog"][-2:])
    if r["report"] is None or r["report"] >= len(r["v"]):
        raise ValueError("Missing or late report")
    sim = a.pt.ba.b.simulator()
    fp, law, x, u = a.pt.population(0, vis)
    pref = a.pt.ba.parameters(fp, vis, "ten")["v0"]
    vel = np.r_[r["v"], r["final_speed"], 0.0]
    track = sim.S.leader_track(0.1 * np.arange(len(vel)), vel)
    for label, lag in LAGS.items():
        k = trigger(r["report"], lag)
        h, g, _ = a.integrate(track, fp, law, x, u, pref, k)
        out[label] = dict(any_contact=a.bt.encode(h), immediate=a.bt.encode(g))
    return out


def before_report(events):
    initial = {p for p, _, _ in events["start"]}
    return [p for p, t, _ in events["report_time"] if p not in initial and t <= -14]


def report(rows, reference, curves, models=a.co.POLICIES):
    base = a.check(reference, 0, models)
    events = a.ff.to_index(c.analyze(curves, reference, models))
    actual = a.ff.to_index(rows)
    if actual.keys() != base.keys():
        raise ValueError("Different approaches")
    stats = np.zeros((len(models), len(MODES), 2, 10, 200), int)
    weather = np.zeros((3, len(MODES), 2), int)
    n_frames = 0
    extra = lost = 0
    for key, row in actual.items():
        old = base[key]
        if any(row[k] != old[k] for k in a.KEYS):
            raise ValueError("Timing metadata differ")
        if set(row) != set(a.KEYS).union(LAGS if "start" in old else ()):
            raise ValueError("Missing or extra treatment")
        if "start" not in old:
            continue
        ix = models.index(row["policy"])
        j = a.co.NUSCENES.index(row["street"])
        v = a.pt.VIS.index(int(row["fog"][-2:]))
        frm = before_report(events[key])
        n_frames += len(frm)
        for i, mode in enumerate(MODES):
            values = a.scores({**old, **row}, mode)
            if mode in LAGS and np.any(values[0, frm]):
                raise ArithmeticError("An earlier contact cannot change")
            stats[ix, i, :, j] += values
            weather[v, i] += values.sum(axis=1)
        original = a.bt.decode(old["report_time"]["any_contact"])
        instant = a.bt.decode(row["image"]["any_contact"])
        extra += int((original & ~instant).sum())
        lost += int((instant & ~original).sum())

    def summarize(z):
        return {k: dict(clear=int(t[0]), near=int(t[1])) for k, t in zip(MODES, z, strict=True)}

    diff = (stats[:, 1, 0] - stats[:, 0, 0]).mean(axis=0) / 8
    return {
        "approaches": len(rows),
        "stops": len(events),
        "all": summarize(stats.sum(axis=(0, 3, 4))),
        "policy": {m: summarize(w.sum(axis=(2, 3))) for m, w in zip(models, stats, strict=True)},
        "visibility": {str(v): summarize(u) for v, u in zip(a.pt.VIS, weather, strict=True)},
        "image_minus_start": a.pt.contrast(diff),
        "contacts_avoided_by_image_time": n_frames,
        "report_to_image": {"gained": extra, "lost": lost},
    }


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    rows = read()
    reference = [r for r in a.read() if r["batch"] == 0]
    if parser.parse_args().simulate:
        raw = a.co.read()
        base = a.ff.to_index(reference)
        actual = a.ff.to_index(rows)
        for m in a.co.POLICIES:
            for r in a.pt.runs(raw, m):
                key = tuple(r[k] for k in a.ff.FIELDS)
                if trial(r, base[key]) != actual[key]:
                    raise ValueError(f"Inconsistent replay {key}")
    print(json.dumps(report(rows, reference, c.read()), indent=2))
