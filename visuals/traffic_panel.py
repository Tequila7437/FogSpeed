"""Assemble complete groups of approaches for the offline traffic view."""

from collections import defaultdict
from fogspeed import cohort as co

NAMES = {"alpamayo": "Alpamayo 1.5", "uniad": "UniAD", "ltf": "LTF", "drivor": "DrivoR"}
LABELS = (
    ("cross", "orig", "Original policy"),
    ("react", "observer", "Observer alone"),
    ("cross", "g8", "Immediate"),
    ("report", "late1", "After 1 s"),
    ("report", "late2", "After 2 s"),
    ("report", "late3", "After 3 s"),
    ("delay", "realtime", "Real time"),
    ("delay", "tight", "Braking limit"),
    ("bias", "low", "20% below"),
    ("bias", "high", "20% above"),
    ("bias", "higher", "40% above"),
)


def counts(rows):
    """Four exclusive platoon outcomes, then lateral failure count in drives."""
    total = len(rows)
    hits = stops = free = lateral = 0
    for r in rows:
        e = co.events(r)
        stops += e["front"]
        hits += e["collision"]
        free += r["first_free"]
        lateral += e["lateral"]
    out = [free, stops * 200 - free, (total - stops - hits) * 200, hits * 200]
    if min(out) < 0 or sum(out) != total * 200 or lateral * 200 > out[2]:
        raise ValueError("Incompatible approach outcomes")
    return out + [lateral]


def panel(rows=None, models=co.POLICIES):
    complete = rows is None
    if complete:
        rows = co.read()
        co.check(rows, phases=co.COMMON)
    by_arm = defaultdict(dict)
    for r in rows:
        if r["kind"] != "st":
            continue
        key = (r["policy"], r["phase"], r["arm"], r["fog"])
        drive = (r["street"], r["seed"])
        if drive in by_arm[key]:
            raise ValueError("Repeated approach")
        by_arm[key][drive] = r
    expected = {(street, seed) for street in co.NUSCENES for seed in "HJ"}
    data = {}
    for model in models:
        data[NAMES[model]] = block = {}
        for phase, arm, label in LABELS:
            result = {}
            for fog in co.STOP:
                group = by_arm[model, phase, arm, fog]
                if set(group) != expected:
                    raise ValueError(f"Incomplete approach group for {model}, {phase}, {arm}, {fog}")
                result[fog] = counts(list(group.values()))
            result["all"] = [sum(x) for x in zip(*result.values())]
            block[label] = result
    if complete:
        from fogspeed import braking_advice as ba

        for name, arms in braking_options(rows, ba.read(), ba.bt.read()).items():
            data[name].update(arms)
    return data


ADVICE = {"none": "No advice", "single": "Single driver", "fixed": "Fixed speed", "ten": "Ten drivers"}


def braking_options(rows, data, reference):
    """Keep the same stopped-car approach while changing the followers' speeds."""
    from fogspeed import braking_advice as ba, following as ff

    trials = ba.validate(data, reference, co.POLICIES)
    records = ff.to_index(row for row in rows if row["phase"] == "delay" and row["arm"] in ba.bt.ARMS)
    if set(records) != set(trials):
        raise ValueError("Missing driving records")
    out = {}
    for m in co.POLICIES:
        block = out[NAMES[m]] = {}
        for rule, title in ADVICE.items():
            entries = block[title] = {}
            for fog in co.STOP:
                batch = []
                both = before = after = 0
                for k, row in records.items():
                    if k[0] != m or k[3] != fog or k[-1] != "tight":
                        continue
                    a = trials[k[:-1] + ("realtime",)]
                    b = trials[k]
                    value = 0
                    if rule in b:
                        flags = ba.bt.decode(b[rule]["immediate"])
                        value = 200 - int(flags.sum())
                        if rule in a:
                            both += 1
                            before += int(ba.bt.decode(a[rule]["immediate"]).sum())
                            after += 200 - value
                    if rule == "none" and value != row["first_free"]:
                        raise ValueError("Reference joint endpoint differs")
                    group_free = 200 - int(ba.bt.decode(b[rule]["any"]).sum()) if rule in b else 0
                    batch.append(dict(row, first_free=value, all_free=group_free))
                if len(batch) != 20:
                    raise ValueError("Incorrect number of fog conditions")
                entries[fog] = counts(batch) + [both, before, after]
            entries["all"] = [sum(items) for items in zip(*entries.values(), strict=True)]
    return out
