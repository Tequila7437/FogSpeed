"""Use identical approaches to compare four speed rules for a ten-vehicle platoon."""

from itertools import product
import numpy as np
from fogspeed import budget as b
from fogspeed import equal_speed as es
from visuals.traffic_panel import NAMES


def key(row):
    return tuple(row[n] for n in b.ff.FIELDS)


def panel(rows=None, steady=None, sources=tuple(b.STREETS), models=b.co.POLICIES):
    if rows is None:
        rows = b.read()
    if steady is None:
        steady = es.read()
    a, c = [b.ff.to_index(values) for values in (rows, steady)]
    expected = 80 * ("nuScenes" in sources) + 55 * ("PandaSet" in sources)
    if a.keys() != c.keys() or len(a) != len(models) * expected:
        raise ValueError("Expected identical groups of approaches")
    out = {src: {} for src in sources}
    for src, m in product(sources, models):
        group = [x for x in rows if x["source"] == src and x["policy"] == m]
        b.summary(group, src, draws=5)
        ref = b.average(group)
        group_data = out[src][NAMES[m]] = {}
        for vis in ("all", "10", "20", "40"):
            cases = [r for r in group if vis == "all" or r["fog"].lstrip("SLF") == vis]
            rules = {
                k: dict(desired=0.0, contact=0, conflict=0)
                for k in ("reference", "single", "fixed", "platoon")
            }
            accepted = 0
            for row in cases:
                v = int(row["fog"].lstrip("SLF"))
                driver = b.population(src, v)[0]["v0"]
                current = c[key(row)]
                if current["source"] != src or ("profiles" in row) != ("contact_free" in current):
                    raise ValueError("Unmatched stopping outcome")
                accepted += int("profiles" in row)
                caps = b.speeds(v)
                for rule, item in rules.items():
                    label = str(v) if rule == "platoon" else rule
                    desired = (
                        es.fixed(driver, src) if rule == "fixed" else np.minimum(driver, caps[label])
                    )
                    item["desired"] += float(desired.mean()) / len(cases)
                    if "profiles" in row:
                        if rule == "fixed":
                            hit = len(current["contact_free"])
                            ok = current["conflict_free"]
                        else:
                            profile = row["profiles"][label]
                            hit, ok = profile["no_contact"], profile["all_free"]
                        if not 0 <= ok <= hit <= 200:
                            raise ValueError("Wrong order of contact and conflict")
                        item["contact"] += hit
                        item["conflict"] += ok
            group_data[vis] = dict(cases=len(cases), stops=accepted, rules=rules)
        x = group_data["all"]["rules"]
        for mode in ("platoon", "single", "reference"):
            for event in ("contact", "conflict"):
                if abs(x[mode][event] - ref[mode][event + "_free"] * len(group) * 200) > 1.0e-8:
                    raise ValueError("Counts differ from the study")
        if abs(x["platoon"]["desired"] - x["fixed"]["desired"]) > 1.0e-10:
            raise ValueError("Average speeds differ")
        if len({round(z["rules"]["fixed"]["desired"], 9) for z in group_data.values()}) != 1:
            raise ValueError("Fixed rule changed with visibility")
    return out
