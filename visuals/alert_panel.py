"""Align first contacts to the observer's report for each group of replays."""

from fogspeed import contact_curve as cc, adoption
from visuals.traffic_panel import NAMES


def group(rows):
    if not rows:
        return None
    data = cc.count(rows)
    if data["tick"][0] < -240 or data["tick"][-1] > 1800:
        raise ValueError("A first contact falls outside the time display")
    return data


def response(rows):
    keys = list(adoption.MODES)
    if not rows:
        raise ValueError("No eligible drives")
    values = {key: 0 for key in keys}
    for row in rows:
        if keys[0] in row:
            for key in keys:
                values[key] += int((~cc.a.bt.decode(row[key])).sum())
    return values


def panel():
    trial = [r for r in cc.a.read() if r["batch"] == 0]
    rows = cc.analyze(cc.read(), trial, cc.a.co.POLICIES)
    delays = adoption.read()
    pooled = adoption.report(delays)
    if response(delays) != pooled["counts"]:
        raise ValueError("Response counts differ from the paired analysis")
    result = {}
    for m, label in [*NAMES.items(), ("all", "All policies")]:
        result[label] = {}
        for fog in (*cc.a.co.STOP, "all"):

            def select(r):
                return (m == "all" or r["policy"] == m) and (fog == "all" or r["fog"] == fog)

            s = group([r for r in rows if select(r)])
            if s is not None:
                subset = [r for r in delays if select(r)]
                if sum("individual_start" in r for r in subset) != s["stops"]:
                    raise ValueError("Different stops in the response comparison")
                s["delays"] = response(subset)
                for rule in cc.MODES:
                    total = sum(int(cc.a.scores(r, rule)[0].sum()) for r in trial if select(r))
                    if s["n"] - s[rule][-1] != total:
                        raise ArithmeticError("Contact times disagree with 120 s outcomes")
            result[label][fog] = s
    return result
