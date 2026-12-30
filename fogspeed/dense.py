"""Test advice timing in conventional and calibrated fog at 10 m visibility.

Run python -m fogspeed.dense for paired estimates and add --simulate to replay
the same 200 platoons on each of the 80 approaches per rendering.
"""

from argparse import ArgumentParser
from itertools import product
import gzip
import json

import numpy as np

from . import alert as a, capture

FILE = a.co.RESULTS / "dense_fog.jsonl.gz"
RULES = ("none", "report_time", "image_plus_3", "image", "start")
METHODS = ("S10", "LF10")


def key(r):
    return r["policy"], r["street"], r["seed"]


def evaluate(r):
    """Hold the test vehicle's motion fixed and vary activation time for ten followers."""
    if r["fog"] not in METHODS or (r["phase"], r["kind"], r["arm"]) != ("delay", "st", "tight"):
        raise ValueError("Expected a 10 m approach with the braking limit")
    if not a.pt.ba.b.accepted(r):
        return {}
    sim = a.pt.ba.b.simulator()
    p, law, x, u = a.pt.population(0, 10)
    limit = a.pt.ba.parameters(p, 10, "ten")["v0"]
    v = [*r["v"], r["final_speed"]]
    if v[-1] > 0:
        v.append(0.0)
    track = sim.S.leader_track(np.arange(len(v)) * 0.1, v)
    output = {}
    for mode in RULES:
        lag = capture.LAGS.get(mode)
        tick = a.step(mode, r["report"]) if lag is None else capture.trigger(r["report"], lag)
        hit, near, _ = a.integrate(track, p, law, x, u, limit, tick)
        output[mode] = {"any_contact": a.bt.encode(hit), "immediate": a.bt.encode(near)}
    return output


def check(rows, fog, models=a.co.POLICIES):
    expected = set(product(models, a.co.NUSCENES, "HJ"))
    if len(rows) != len(expected) or {key(r) for r in rows} != expected:
        raise ValueError("Incomplete 10 m comparison")
    for r in rows:
        if r["fog"] != fog or (r["phase"], r["kind"], r["arm"]) != ("delay", "st", "tight"):
            raise ValueError("Invalid recording")
        if not 0 < len(r["v"]) <= 240 or r["v"][0] != 10.0 or not np.isfinite(r["v"]).all():
            raise ValueError("Invalid initial speed or duration")
        if r["report"] is not None:
            capture.trigger(r["report"], 7)
            if not r["report"] < len(r["v"]):
                raise ValueError("Invalid report time")
        keep = a.co.stop_events(r)["front"]
        actions = r["advice"]
        if set(actions) != (set(RULES) if keep else set()):
            raise ValueError("Check whether the stop qualifies")
        for k, b in actions.items():
            if set(b) != {"any_contact", "immediate"}:
                raise ValueError("Expected both outcomes")
            a.scores(actions, k)
            if k not in ("start", "none") and r["report"] is None and b != actions["none"]:
                raise ValueError("Advice acted on a missing report")
    return {key(r): r for r in rows}


def analyze(rows, fog, models=a.co.POLICIES):
    check(rows, fog, models)
    data = np.zeros((len(models), len(RULES), 2, 10, 200), int)
    events = np.zeros((len(models), 4), int)
    for r in rows:
        i = models.index(r["policy"])
        j = a.co.NUSCENES.index(r["street"])
        z = a.co.stop_events(r)
        events[i] += [z["front"], z["collision"], z["lateral"], z["front"] and r["report"] is not None]
        for k, mode in enumerate(RULES):
            data[i, k, :, j] += a.scores(r["advice"], mode)

    def table(x, e):
        tests = {
            k: dict(clear=int(v[0]), near=int(v[1]))
            for k, v in zip(RULES, x.sum(axis=(2, 3)), strict=True)
        }
        return dict(
            stops=int(e[0]),
            collisions=int(e[1]),
            lateral=int(e[2]),
            reported_stops=int(e[3]),
            advice=tests,
        )

    result = table(data.sum(axis=0), events.sum(axis=0))
    result["policy"] = {m: table(data[i], events[i]) for i, m in enumerate(models)}
    result["replays"] = len(rows) * 200
    result["effects"] = {}
    for mode in ("report_time", "image"):
        delta = (data[:, RULES.index("start"), 0] - data[:, RULES.index(mode), 0]).mean(axis=0) / 2
        effect = a.pt.contrast(delta)
        effect["streets"] = dict(zip(a.co.NUSCENES, delta.mean(axis=1).tolist(), strict=True))
        result["effects"][mode] = effect
    return result


def conventional(records, alerts, frames, models=a.co.POLICIES):
    alerts = a.ff.to_index(r for r in alerts if r["batch"] == 0)
    images = a.ff.to_index(frames)
    rows = []
    for r in records:
        if r["policy"] not in models or (r["phase"], r["kind"], r["fog"], r["arm"]) != (
            "delay",
            "st",
            "S10",
            "tight",
        ):
            continue
        index = tuple(r[k] for k in a.ff.FIELDS)
        origin = alerts[index]
        camera = images[index]
        if origin["report"] != r["report"] or camera["report"] != r["report"]:
            raise ValueError("First report mismatch")
        fields = {**origin, **camera}
        rows.append(dict(r, advice={k: fields[k] for k in RULES if k in fields}))
    check(rows, "S10", models)
    return rows


def compare(left, right):
    x, y = (check(g, fg) for g, fg in zip((left, right), METHODS, strict=True))
    z = {f: analyze(h, f) for f, h in zip(METHODS, (left, right), strict=True)}
    paired = [k for k in x if x[k]["advice"] and y[k]["advice"]]
    z["common_stops"] = len(paired)
    for f, table in zip(METHODS, (x, y), strict=True):
        z[f]["on_common_stops"] = {
            k: sum(int(a.scores(table[j]["advice"], k)[0].sum()) for j in paired) for k in RULES
        }
    return z


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--simulate", action="store_true")
    opt = cli.parse_args()
    first = conventional(a.co.read(), a.read(), capture.read())
    second = read()
    if opt.simulate:
        for z in first + second:
            if evaluate(z) != z["advice"]:
                raise ValueError((z["fog"], key(z)))
    print(json.dumps(compare(first, second), indent=2))
