"""Read the five speed schedules for the three calibrated visibility levels."""

from fogspeed import calibrated_advice as ca


def panel():
    rows = ca.read()
    cases = ca.records()
    if len(rows) != len(cases) or set(map(ca.key, rows)) != set(map(ca.key, cases)):
        raise ValueError("Missing or repeated approaches")
    reference = {ca.key(c): c for c in cases}
    for r in rows:
        if any((a in r) != ca.co.accepted(reference[ca.key(r)]) for a in ca.ARMS):
            raise ValueError("Inconsistent stopping outcome")
    labels = {
        "all": "All policies",
        "alpamayo": "Alpamayo 1.5",
        "uniad": "UniAD",
        "ltf": "LTF",
        "drivor": "DrivoR",
    }
    table = {}
    for policy, label in labels.items():
        table[label] = {}
        for fog in ("all", *ca.FOG):
            selected = [
                r
                for r in rows
                if (policy == "all" or r["policy"] == policy) and (fog == "all" or r["fog"] == fog)
            ]
            n = (4 if policy == "all" else 1) * (3 if fog == "all" else 1) * 20
            if len(selected) != n:
                raise ValueError("Unpaired street or condition")
            cell = ca.totals(selected)
            for k in ca.ARMS:
                count = sum(int(r[k]["hit"], 16).bit_count() for r in selected if "start" in r)
                if cell[k]["contacts"] != count or count + cell[k]["successes"] != cell["replays"]:
                    raise ValueError("Inconsistent platoon event counts")
            table[label][fog] = cell
    return table
