"""Bound the success of advice that first changes a platoon at a camera frame.

Run python3 -m fogspeed.advice_deadline and use --simulate to replay the cars.
Each qualifying lead trajectory is fixed. A contact occurring before or at
an update remains a contact, even if the update prevents every later one.
"""

import argparse
import gzip
import json
import numpy as np

from . import alert as a, capture, contact_curve, dense, roads

FILE = a.co.RESULTS / "advice_deadline.jsonl.gz"
META = (*a.ff.FIELDS, "report", "batch")
CLOCK = 20
N = 200
SEED = 2026122925


def inventory():
    records = a.co.read()
    cases = a.ff.to_index([r for m in a.co.POLICIES for r in a.pt.runs(records, m)])
    source = a.read()
    for j in a.pt.BATCHES:
        ref = a.check([r for r in source if r["batch"] == j], j, a.co.POLICIES)
        if set(ref) != set(cases):
            raise ValueError("Inconsistent approach list")
        for key, r in cases.items():
            yield r, ref[key]
    extra = dense.read()
    dense.check(extra, "LF10")
    for r in extra:
        yield r, {**{k: r[k] for k in a.ff.FIELDS}, **r["advice"], "batch": 0, "report": r["report"]}


def identifier(q):
    return tuple(q[k] for k in META)


def replay(r, ref):
    out = {k: ref[k] for k in META}
    if any(r[k] != ref[k] for k in (*a.ff.FIELDS, "report")):
        raise ValueError("Misaligned report")
    if a.pt.ba.b.accepted(r) != ("start" in ref):
        raise ValueError("Unexpected qualification status")
    if "start" not in ref:
        return out
    report = capture.trigger(r["report"], 7)
    vis = int(r["fog"][-2:])
    p, law, x, u = a.pt.population(ref["batch"], vis)
    cap = a.pt.ba.parameters(p, vis, "ten")["v0"]
    v = np.r_[r["v"], r["final_speed"], 0.0]
    track = a.pt.ba.b.simulator().S.leader_track(np.arange(len(v)) * 0.1, v)
    for name, when in (("report_time", report), ("start", 0)):
        hit, near, path = a.integrate(track, p, law, x, u, cap, when, True)
        ticks, _ = contact_curve.events(path, track[2], law["L"])
        if not np.array_equal(hit, ticks > 0):
            raise ValueError("Impact and first zero gap differ")
        if dict(any_contact=a.bt.encode(hit), immediate=a.bt.encode(near)) != ref[name]:
            raise ValueError("Reference outcomes differ")
        out[name] = [[int(i), int(ticks[i])] for i in np.flatnonzero(hit)]
        del path
    return out


def check(q, ref):
    if identifier(q) != identifier(ref):
        raise ValueError("Different approach, sample or report")
    if set(q) != set(META) | ({"report_time", "start"} if "start" in ref else set()):
        raise ValueError("Unexpected start or stop")
    if "start" not in ref:
        return
    image = capture.trigger(q["report"], 0)
    if not 0 <= image <= 2400 - 14:
        raise ValueError("Invalid image time")
    for m in ("start", "report_time"):
        expected = np.flatnonzero(a.bt.decode(ref[m]["any_contact"])).tolist()
        if [i for i, t in q[m]] != expected or any(
            type(t) is not int or not 0 < t <= 2400 for i, t in q[m]
        ):
            raise ValueError("Missing, repeated or mistimed contact")


def lead_ticks(gaps, early_contacts):
    """Return the smallest lead in 50 ms steps compatible with the early count."""
    if early_contacts < 0 or any(type(g) is not int for g in gaps):
        raise ValueError("Invalid number of contacts or time steps")
    advance = 0
    while sum(g >= advance for g in gaps) > early_contacts:
        advance += 1
    return advance


def bound(data):
    live = [q for q in data if "start" in q]
    pairs = N * len(data)
    stops = N * len(live)
    early = sum(len(q["start"]) for q in live)
    gaps = [capture.trigger(q["report"], 0) - t for q in live for _, t in q["report_time"]]
    cutoff = lead_ticks(gaps, early)
    by_frame = sum(g >= 0 for g in gaps)
    by_report = sum(g >= -14 for g in gaps)
    return dict(
        pairs=pairs,
        replays=stops,
        early_contacts=early,
        late_contacts=len(gaps),
        by_image=by_frame,
        by_report=by_report,
        observed=stops - early,
        max_image=stops - by_frame,
        max_report=stops - by_report,
        excess=100.0 * (by_frame - early) / pairs,
        lead_s=cutoff / CLOCK if stops else None,
        at_lead=sum(g >= cutoff for g in gaps),
        previous=sum(g >= cutoff - 1 for g in gaps) if cutoff else None,
    )


def resample(rows):
    groups = roads.units(a.co.NUSCENES, "log")[0]
    street = {s: j for j, g in enumerate(groups) for s in g}
    delta = np.zeros((len(groups), N), int)
    n = np.zeros(len(groups), int)
    for q in rows:
        j = street[q["street"]]
        n[j] += 1
        if "start" not in q:
            continue
        frame = capture.trigger(q["report"], 0)
        for i, t in q["report_time"]:
            delta[j, i] += int(t <= frame)
        for i, _ in q["start"]:
            delta[j, i] -= 1
    if len(n) != 6 or np.min(n) == 0:
        raise ValueError("Incorrect set of linked streets")
    sums = delta.sum(axis=1)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(6, [1 / 6] * 6, size=10000)
    samples = rng.multinomial(N, [1 / N] * N, size=10000)
    diff = 100.0 * ((w @ delta) * samples).sum(axis=1) / (N * (w @ n))
    return dict(interval=np.percentile(diff, [2.5, 97.5]).tolist(), by_group=sums.tolist())


def report(rows, simulate=False):
    lookup = {identifier(s): (r, s) for r, s in inventory()}
    if len(rows) != 1680 or set(lookup) != set(map(identifier, rows)) or len(lookup) != len(rows):
        raise ValueError("Incomplete or repeated record")
    for row in rows:
        r, ref = lookup[identifier(row)]
        check(row, ref)
        if simulate and row != replay(r, ref):
            raise ValueError("Incorrect contact time")
    result = {}
    for label, batch, fog in [
        ("main", 0, False),
        ("calibrated", 0, True),
        *((str(j), j, False) for j in a.pt.BATCHES if j),
    ]:
        records = [r for r in rows if r["batch"] == batch and (r["fog"] == "LF10") == fog]
        result[label] = dict(
            all=bound(records),
            models={m: bound([r for r in records if r["policy"] == m]) for m in a.co.POLICIES},
            fog={
                v: bound([r for r in records if r["fog"] == v])
                for v in sorted({r["fog"] for r in records})
            },
        )
        if not batch:
            result[label]["comparison"] = resample(records)
    return result


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), indent=2, allow_nan=False))
