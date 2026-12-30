"""Count the first contact in every platoon per second and following position."""

import numpy as np
from fogspeed import queue as q, travel as tv
from visuals.traffic_panel import NAMES
from visuals.reach_panel import panel as reach


def panel():
    trips = tv.read()
    rows = q.read()
    stats = q.report(rows, trips)
    reference = q.ff.to_index(trips)
    answer = {}
    for m, title in list(NAMES.items()) + [("all", "All policies")]:
        models = [m] if m != "all" else tv.co.POLICIES
        by = {}
        for fog in tv.co.STOP:
            selected = [r for r in rows if r["policy"] in models and r["fog"] == fog]
            n = len(selected) * 200
            count = sum("fixed" in r for r in selected)
            if n != 4000 * len(models):
                raise ValueError("Invalid sample size")
            block = dict(n=n, stops=count)
            for mode in tv.RULES:
                a = np.zeros((121, 10), int)
                for r in selected:
                    old = reference[tuple(r[f] for f in q.ff.FIELDS)]
                    for j, i, _ in r.get(mode, []):
                        tick = old[mode]["first"][j]
                        if not 1 <= i <= 10 or not 1 <= tick <= 2400:
                            raise ValueError("Invalid contact")
                        a[(tick + 19) // 20, i - 1] += 1
                block[mode] = a.cumsum(0)
            by[fog] = block
        combined = {key: sum(r[key] for r in by.values()) for key in ("n", "stops", *tv.RULES)}
        for mode in tv.RULES:
            final = combined["stops"] * 200 - combined[mode][-1].sum()
            if final != stats[m][mode]["clear"][-1]:
                raise ArithmeticError("Incorrect 120 s totals")
        by["all"] = combined
        for r in by.values():
            for mode in tv.RULES:
                r[mode] = r[mode].tolist()
        answer[title] = by
    for label, conditions in reach().items():
        for fog, result in conditions.items():
            original = answer[label][fog]
            if result["n"] != original["n"] or result["stops"] != original["stops"]:
                raise ValueError("Comparison uses different driving traces")
            if result["levels"]["10"]["positions"][1:11] != original["ten"][-1]:
                raise ValueError("Full advice changes recorded first contacts")
            original["coverage"] = result["levels"]
    from visuals.alert_panel import panel as reports

    for label, conditions in reports().items():
        for fog, data in conditions.items():
            block = answer[label][fog]
            if bool(data) != bool(block["stops"]):
                raise ValueError("Enumeration of successful stops differs")
            if data and (data["stops"] != block["stops"] or data["start"][-1] != sum(block["ten"][-1])):
                raise ValueError("First contacts differ under early advice")
            block["timing"] = data
    from visuals.offset_panel import attach

    attach(answer)
    return answer
