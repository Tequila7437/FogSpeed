"""Match each driver's mean desired speed without using the current fog.

Run python -m fogspeed.equal_speed to compare approaches, or add --simulate
to replay each platoon from the matched driving records.
"""

import argparse
import gzip
import json
import numpy as np
from . import budget as b
from . import driver_draws as dd

RESULT = b.co.RESULTS / "equal_speed.jsonl.gz"


def fixed(desired, source):
    """Average the clipped speeds over all scheduled weather conditions."""
    if desired.shape != (200, 10) or np.min(desired) <= 0 or not np.isfinite(desired).all():
        raise ValueError("Expected positive speeds for 200 ten-vehicle platoons")
    caps = [b.limit(int(f.lstrip("SLF")), 10) for f in b.FOG[source]]
    x = np.minimum(desired[None, :, :], np.asarray(caps)[:, None, None])
    return np.mean(x, axis=0)


def replay(records, source, model):
    sim = b.simulator()
    for row in b.group(records, source, model):
        event = {k: row[k] for k in b.ff.FIELDS}
        event["source"] = source
        if b.accepted(row):
            vis = int(row["fog"].lstrip("SLF"))
            fp, law, x, v = b.population(source, vis)
            user = dict(fp, v0=fixed(fp["v0"], source))
            speed = [*row["v"], row["final_speed"]]
            if speed[-1] > 0:
                speed.append(0.0)
            path = sim.S.leader_track(np.arange(len(speed)) * 0.1, speed)
            state = sim.D.simulate(path, user, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
            event["contact_free"] = np.flatnonzero(~state["collided"].any(axis=1)).tolist()
            event["conflict_free"] = int((~state["conflict"].any(axis=1)).sum())
        yield event


def summary(rows, paired, original, source, draws=10000):
    """Joint outcomes include every approach, including unsuccessful stops."""
    valid = b.ff.to_index(original)
    current = b.ff.to_index(rows)
    matched = b.ff.to_index(paired)
    if not (set(valid) == set(current) == set(matched)):
        raise ValueError("Unpaired drives")
    streets = b.STREETS[source]
    expected = 80 if source == "nuScenes" else 55
    if len(valid) != expected or any(r["source"] != source for r in rows + paired + original):
        raise ValueError("Wrong record group")
    delta = np.zeros((len(streets), 200))
    joint = {v: np.zeros(5) for v in b.ad.VISIBILITY}
    for k, obs in valid.items():
        event, ref = current[k], matched[k]
        vis = int(obs["fog"].lstrip("SLF"))
        t = joint[vis]
        t[0] += 1
        if "profiles" not in obs:
            if "contact_free" in event or "conflict_free" in event or "platoon" in ref:
                raise ValueError("Unexpected platoon after a failed stop")
            continue
        base = obs["profiles"][str(vis)]
        for which, key, sign in ((ref, "platoon", 1), (event, "contact_free", -1)):
            ids = which[key]
            if ids != sorted(set(ids)) or not set(ids).issubset(range(200)):
                raise ValueError("Unexpected platoon identifiers")
            delta[streets.index(obs["street"]), ids] += sign
        if base["no_contact"] != len(ref["platoon"]) or not 0 <= event["conflict_free"] <= len(
            event["contact_free"]
        ):
            raise ValueError("Counts disagree")
        t[1:] += [
            len(event["contact_free"]),
            base["no_contact"],
            event["conflict_free"],
            base["all_free"],
        ]
    if min(v[0] for v in joint.values()) <= 0:
        raise ValueError("A visibility is missing")
    delta /= expected // len(streets)
    effects = dict(zip(streets, delta.mean(1)))
    grouping = "log" if source == "nuScenes" else "scene"
    point = b.roads.sensitivity(effects, grouping, draws)
    point["p_flip"] = b.permutation(effects, grouping)
    point["two_way"] = dd.contrast(delta, source, draws)

    def ratios(t):
        return dict(
            zip(
                (
                    "fixed_contact_free",
                    "matched_contact_free",
                    "fixed_conflict_free",
                    "matched_conflict_free",
                ),
                t[1:] / (200 * t[0]),
            )
        )

    rates = ratios(sum(joint.values()))
    if abs(rates["matched_contact_free"] - rates["fixed_contact_free"] - point["change"]) > 1.0e-12:
        raise ValueError("Wrong denominator")
    return dict(overall=rates, by_visibility={v: ratios(z) for v, z in joint.items()}, contrast=point)


def report(rows, paired, original, draws=10000):
    indices = [b.ff.to_index(r) for r in (rows, paired, original)]
    if any(len(ix) != 540 for ix in indices):
        raise ValueError("Expected 540 approaches")
    out = {}
    for source in b.STREETS:

        def subset(index, m):
            return [r for r in index.values() if r["policy"] == m and r["source"] == source]

        group = {}
        for m in b.co.POLICIES:
            inputs = [subset(ix, m) for ix in indices]
            dd.matrix(inputs[1], inputs[2], source)
            group[m] = summary(*inputs, source, draws=draws)
        corrected = b.matched.holm({m: x["contrast"]["p_flip"] for m, x in group.items()})
        for m, p in corrected.items():
            group[m]["contrast"]["adjusted"] = p
        out[source] = group
    return out


def read():
    with gzip.open(RESULT, "rt", encoding="utf-8") as fp:
        return [json.loads(r) for r in fp]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    args = ap.parse_args()
    rows = read()
    if args.simulate:
        records = b.co.read()
        fresh = [r for s in b.STREETS for m in b.co.POLICIES for r in replay(records, s, m)]
        if b.ff.to_index(rows) != b.ff.to_index(fresh):
            raise ValueError("Replayed records changed")
    print(json.dumps(report(rows, dd.read(), b.read()), allow_nan=False, indent=2))
