"""Reconstruct the first contacts by image capture and by the first report at 10 m.

Run python3 -m fogspeed.dense_events to replay both renderings. Each count uses
the same 200 platoons per qualifying stop. A platoon can contribute at most one
first contact per approach, including contacts at the exact boundary.
"""

import json

from . import contact_curve as curve
from . import dense


def timed(rows, fog):
    """Index the event times for qualifying stops with a report."""
    source = dense.check(rows, fog)
    events = {}
    for key, row in source.items():
        if not row["advice"] or row["report"] is None:
            continue
        reference = {f: row[f] for f in curve.a.ff.FIELDS}
        reference.update(row["advice"], batch=0, report=row["report"])
        events[key] = curve.trial(row, reference)
    return events


def outcomes(events):
    stats = {"approaches": len(events), "replays": len(events) * 200}
    for mode in curve.MODES:
        by_capture = by_report = last = 0
        for row in events:
            report = curve.a.step("report_time", row["report"])
            image = dense.capture.trigger(row["report"], 0)
            if report is None or image is None:
                raise ValueError("Expected an observed stop")
            seen = set()
            for i, t, position in row[mode]:
                if not 0 <= i < 200 or i in seen or not 1 <= position <= 11 or not 0 < t + report <= 2400:
                    raise ValueError("Invalid first contact")
                seen.add(i)
                by_capture += int(t + report <= image)
                by_report += int(t <= 0)
            last += len(seen)
        stats[mode] = {"image": by_capture, "report": by_report, "end": last}
    return stats


def summary(rows, events):
    groups = {}
    for fog in dense.METHODS:
        src = dense.check(rows[fog], fog)
        if {key for key, s in src.items() if s["advice"] and s["report"] is not None} != events[
            fog
        ].keys():
            raise ValueError("Missing or extra qualifying stops")
        for key, r in events[fog].items():
            if dense.key(r) != key or r["fog"] != fog or r["report"] != src[key]["report"]:
                raise ValueError("The report belongs to a different approach")
    common = set.intersection(*(set(events[f]) for f in dense.METHODS))
    for fog in dense.METHODS:
        cell = events[fog]
        groups[fog] = {
            "stops_without_report": sum(bool(r["advice"]) and r["report"] is None for r in rows[fog]),
            "all_reported": outcomes(cell.values()),
            "both_reported": outcomes([cell[k] for k in sorted(common)]),
            "policy": {
                m: outcomes([z for z in cell.values() if z["policy"] == m]) for m in dense.a.co.POLICIES
            },
        }
    return groups


def match_archive(events):
    base = [r for r in curve.read() if r["fog"] == "S10" and "start" in r]
    if len(base) != len(events) or {dense.key(s): s for s in base} != events:
        raise ValueError("Conventional fog does not match the original events")


def main():
    records = dense.conventional(dense.a.co.read(), dense.a.read(), dense.capture.read())
    base = timed(records, "S10")
    match_archive(base)
    calibrated = dense.read()
    trial = timed(calibrated, "LF10")
    results = summary({"S10": records, "LF10": calibrated}, {"S10": base, "LF10": trial})
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
