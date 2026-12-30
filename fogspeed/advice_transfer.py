"""Compare early advice with the first camera report on the transfer routes.

Run python -m fogspeed.advice_transfer. Use --simulate to repeat the replays.
The two datasets have separate driver samples and use the offline observer.
"""

import argparse
import gzip
import json
from statistics import median

import numpy as np

from . import alert, budget, cohort, roads
from .braking_traffic import encode

FILE = cohort.RESULTS / "advice_transfer.jsonl.gz"
DATA = {"nuScenes": "ncar", "PandaSet": "pcar"}
TIMES = ("report_time", "start")
FIELDS = ("policy", "phase", "street", "fog", "seed", "report")


def select(records, source, model):
    phase = DATA[source]
    if model not in cohort.POLICIES:
        raise ValueError("Unknown policy")
    cases = [r for r in records if r["phase"] == phase and r["policy"] == model]
    cohort.check(cases, [model], [phase])
    return [r for r in cases if r["arm"] == "g8" and r["kind"] == "st"]


def replay(case, source):
    if case["phase"] != DATA[source] or case["kind"] != "st" or case["arm"] != "g8":
        raise ValueError("Expected an offline stopping trial with the layer")
    item = {k: case[k] for k in FIELDS}
    report = case["report"]
    if report is not None and (type(report) is not int or not 0 <= report < len(case["v"])):
        raise ValueError("Report outside the measured trajectory")
    if not budget.accepted(case):
        return item
    visibility = int(case["fog"][-2:])
    params, law, x, v = budget.population(source, visibility)
    limit = np.minimum(params["v0"], budget.limit(visibility, 10))
    speeds = [*case["v"], case["final_speed"]]
    if speeds[-1] > 0:
        speeds.append(0.0)
    track = budget.simulator().S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    for mode in TIMES:
        when = alert.step(mode, report)
        hit, near, _ = alert.integrate(track, params, law, x, v, limit, when)
        item[mode] = {"any_contact": encode(hit), "immediate": encode(near)}
    return item


def key(item):
    return tuple(item[k] for k in FIELDS)


def validate(outcomes, cases, source):
    index = {key(r): r for r in outcomes}
    if not cases or len(index) != len(outcomes) or len(index) != len(cases):
        raise ValueError("Incomplete or repeated attempts")
    if index.keys() != {key(r) for r in cases}:
        raise ValueError("Timing or scenario mismatch")
    controls = {}
    if source == "PandaSet":
        controls = {
            (r["policy"], r["street"], r["fog"], r["seed"]): r
            for r in budget.read()
            if r["source"] == source
        }
        if len(controls) != len(cohort.POLICIES) * len(cohort.PANDASET) * len(cohort.FOG):
            raise ValueError("Missing reference")
    for case in cases:
        r = index[key(case)]
        stop = budget.accepted(case)
        if set(r) != set(FIELDS).union(TIMES if stop else ()):
            raise ValueError("Incorrect stop or incomplete comparison")
        if stop:
            for mode in TIMES:
                if set(r[mode]) != {"any_contact", "immediate"}:
                    raise ValueError("Missing endpoint")
                alert.scores(r, mode)
        if controls:
            entry = controls[r["policy"], r["street"], r["fog"], r["seed"]]
            if ("profiles" in entry) != stop:
                raise ValueError("Stopping outcomes differ")
            if stop:
                ref = entry["profiles"][str(int(r["fog"][-2:]))]
                if ref["no_contact"] != alert.scores(r, "start")[0].sum():
                    raise ValueError("Early advice differs from the speed comparison")


def paired(rows):
    if not rows:
        raise ValueError("Missing runs")
    late, early = [np.stack([alert.scores(r, t) for r in rows]) for t in TIMES]
    out = {"stops": sum("start" in r for r in rows), "pairs": 200 * len(rows)}
    for i, name in enumerate(("platoon", "immediate")):
        diff = early[:, i] - late[:, i]
        out[name] = {
            "report": int(late[:, i].sum()),
            "start": int(early[:, i].sum()),
            "gain": int((diff > 0).sum()),
            "loss": int((diff < 0).sum()),
        }
    return out


def report(rows, source):
    streets = budget.STREETS[source]
    by_street = {s: paired([r for r in rows if r["street"] == s]) for s in streets}
    change = [(a["platoon"]["start"] - a["platoon"]["report"]) / a["pairs"] for a in by_street.values()]
    by_fog = {f: paired([r for r in rows if r["fog"] == f]) for f in cohort.FOG}
    groups = sum(roads.units(streets, "session"), [])
    blocks = [paired([r for r in rows if r["street"] in g]) for g in groups]
    return {
        **paired(rows),
        "street_median": median(change),
        "improved": sum(d > 0 for d in change),
        "worse": sum(d < 0 for d in change),
        "by_fog": by_fog,
        "groups": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    records = cohort.read()
    with gzip.open(FILE, "rt") as handle:
        rows = [json.loads(line) for line in handle]
    if not rows or any(
        r["phase"] not in DATA.values() or r["policy"] not in cohort.POLICIES for r in rows
    ):
        raise ValueError("Unexpected dataset or policy")
    result = {}
    for source, phase in DATA.items():
        subset = [r for r in rows if r["phase"] == phase]
        result[source] = {}
        for model in cohort.POLICIES:
            cases = select(records, source, model)
            outcomes = [r for r in subset if r["policy"] == model]
            validate(outcomes, cases, source)
            if args.simulate:
                known = {key(r): r for r in outcomes}
                for case in cases:
                    if replay(case, source) != known[key(case)]:
                        raise ValueError(key(case))
            result[source][model] = report(outcomes, source)
        result[source]["all"] = report(subset, source)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
