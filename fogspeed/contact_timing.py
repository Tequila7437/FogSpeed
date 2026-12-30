"""Hold the lead trajectory and platoon fixed while changing when drivers act.

Run python -m fogspeed.contact_timing. The conditional comparison counts a
platoon once at its first contact during the 120 s run. The full comparison
also charges unsuccessful approaches to each of the 200 assigned platoons.
"""

import gzip
import json

import numpy as np

from . import advice_transfer, alert, capture, cohort, contact_curve, dense, roads


N = 200
TIMES = ("report_time", "start")
FIELDS = ("policy", "street", "fog", "seed")


def index(data):
    table = {}
    for row in data:
        key = tuple(row[n] for n in FIELDS)
        if key in table:
            raise ValueError(f"Duplicate approach {key}")
        table[key] = row
    return table


def timing_data():
    source = cohort.read()
    main = [v for v in alert.read() if v["batch"] == 0]
    frame = index(capture.read())
    front = index(r for r in source if r["phase"] == "delay" and r["arm"] == "tight")
    curve = index(contact_curve.read())
    contact_curve.analyze(list(curve.values()), main, cohort.POLICIES)
    keyset = set(index(main))
    if keyset != set(front) or keyset != set(frame):
        raise ValueError("Incomplete driving records")
    rows = []
    for key, record in index(main).items():
        x, f, e = front[key], frame[key], curve[key]
        if not (record["report"] == x["report"] == f["report"] == e["report"]):
            raise ValueError("First report mismatch")
        if any(f[t] != record[t] for t in alert.KEYS):
            raise ValueError("Different camera configuration")
        stop = bool(cohort.stop_events(x)["front"])
        if ("image" in f) != stop or ("start" in record) != stop:
            raise ValueError("Replayed trials must have a qualifying stop")
        item = {**record}
        if stop:
            item["image"] = f["image"]
            item["times"] = e
        rows.append(item)
    yield "main", rows, "log"
    d = dense.read()
    dense.check(d, "LF10")
    yield "calibrated", [{**{t: v[t] for t in FIELDS}, **v["advice"]} for v in d], "log"
    with gzip.open(advice_transfer.FILE, "rt") as fp:
        transfer = [json.loads(t) for t in fp]
    records = [r for r in transfer if r["phase"] == "pcar"]
    cases = [q for model in cohort.POLICIES for q in advice_transfer.select(source, "PandaSet", model)]
    advice_transfer.validate(records, cases, "PandaSet")
    yield "transfer", records, "session"


def contrast(rows, mode, rule, draws=10000):
    """Recompute the number of replays in every draw of road and platoon groups."""
    blocks = sum(roads.units({s["street"] for s in rows}, rule), [])
    slots = {s: j for j, group in enumerate(blocks) for s in group}
    size = np.zeros(len(blocks), int)
    count = np.zeros(len(blocks), int)
    diff = np.zeros((len(blocks), N), float)
    for r in rows:
        j = slots[r["street"]]
        size[j] += 1
        if "start" in r:
            count[j] += 1
            diff[j] += alert.scores(r, "start")[0] - alert.scores(r, mode)[0]
    if not np.all(count > 0):
        raise ValueError("Conditional interval requires a stop in each sampled group")
    g = len(blocks)
    rng = np.random.default_rng(2026122989)
    weights = rng.multinomial(g, [1 / g] * g, size=draws)
    platoons = rng.multinomial(N, [1 / N] * N, size=draws)
    num = ((weights @ diff) * platoons).sum(1)
    result = dict(groups=g, by_group=[int(i) for i in diff.sum(1)])
    for title, den in (("all", size), ("stops", count)):
        delta = 100 * num / (N * (weights @ den))
        result[title] = dict(
            change_pp=float(100 * diff.sum() / (N * den.sum())),
            ci_pp=np.percentile(delta, (2.5, 97.5)).tolist(),
        )
    return result


def counts(rows, has_camera):
    if not rows or len(index(rows)) != len(rows):
        raise ValueError("Missing approaches")
    fields = TIMES + (("image",) if has_camera else ())
    stops = [r for r in rows if "start" in r]
    n = N * len(stops)
    result = dict(drives=len(rows), all_pairs=N * len(rows), qualifying=len(stops), replays=n)
    if any(("start" in r) != (t in r) for r in rows for t in fields):
        raise ValueError("Inconsistent denominators")
    flags = {
        t: np.stack([alert.bt.decode(r[t]["any_contact"]) for r in stops])
        if stops
        else np.zeros((0, N), bool)
        for t in fields
    }
    for label, current in flags.items():
        hits = int(current.sum())
        result[label] = dict(
            contacts=hits,
            contact_pct=100 * hits / n if n else None,
            successes=n - hits,
            success_pct=100 * (n - hits) / result["all_pairs"],
            avoided=int((current & ~flags["start"]).sum()),
            introduced=int((~current & flags["start"]).sum()),
        )
    if stops and all("times" in r for r in stops):
        for label in TIMES:
            timed = [v for r in stops for _, v, _ in r["times"][label]]
            if len(timed) != result[label]["contacts"]:
                raise ValueError("Timing ledger mismatch")
            result[label].update(
                by_image=sum(v <= -14 for v in timed), by_report=sum(v <= 0 for v in timed)
            )
    return result


def report():
    summary = {}
    for test, rows, rule in timing_data():
        retain = test != "transfer"
        total = counts(rows, retain)
        total["policies"] = {
            m: counts([r for r in rows if r["policy"] == m], retain) for m in cohort.POLICIES
        }
        total["visibility"] = {
            f: counts([r for r in rows if r["fog"] == f], retain)
            for f in sorted({r["fog"] for r in rows})
        }
        for mode in ("report_time", "image") if retain else ("report_time",):
            total[mode]["to_start"] = contrast(rows, mode, rule)
        summary[test] = total
    return summary


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
