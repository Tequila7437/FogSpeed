"""Transfer visibility-based and fixed speed advice to PandaSet.

Run python -m fogspeed.travel_transfer to aggregate the archived driver
outcomes, or add --simulate to regenerate them from the motion records.
"""

import argparse
import gzip
import json
import numpy as np
from . import advice_transfer as transfer, equal_speed, fixed_comparison as fixed
from . import limits, roads


co = limits.co
FILE = co.RESULTS / "travel_transfer.jsonl.gz"
SOURCE = "PandaSet"
KEY = ("policy", "street", "kind", "fog", "seed", "arm")
LEVELS = ("10", "20", "40")


def key(row):
    return tuple(row[k] for k in KEY)


def parameters(fp, visibility, rule):
    if rule == "fixed":
        return dict(fp, v0=equal_speed.fixed(fp["v0"], SOURCE))
    return limits.speeds(fp, visibility, rule)


def measure(out, x):
    z = limits.extract(out, x)
    first = np.nan_to_num(out["t_crash"], nan=np.inf).min(axis=1)
    z["by_eight"] = limits.bt.encode(first <= 8.0 + 1.0e-10)
    return z


def simulate(r, law, settings=fixed.METHODS):
    if (
        r["phase"] != "pcar"
        or r["arm"] != "g8"
        or r["kind"] != "st"
        or r["street"] not in co.PANDASET
        or law not in limits.LAWS
    ):
        raise ValueError("Expected a PandaSet approach with the layer")
    row = {k: r[k] for k in KEY}
    row["law"] = law
    if not co.accepted(r):
        return row
    vis = int(row["fog"][-2:])
    fp, model, x, u = limits.law.initial(SOURCE, vis, law)
    sim = limits.law.simulator().D if law == "standard" else limits.law.engine()
    lead = limits.law.lead_path(r)
    for rule in settings:
        if rule not in fixed.METHODS:
            raise ValueError("Invalid rule")
        params = parameters(fp, vis, rule)
        out = sim.simulate(
            lead, params, idm=model, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=200
        )
        if sim.init_state_mismatch(out["init_aware"], x, lead, params["rvis"], model["L"]):
            raise ValueError("Initial awareness differs")
        row[rule] = measure(out, x)
        del out
    return row


def read(path=FILE):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def validate(rows, sources, model, law):
    original = transfer.select(sources, SOURCE, model)
    given = {key(r): r for r in original}
    if (
        len(rows) != 55
        or len(given) != 55
        or {key(r) for r in rows} != given.keys()
        or {r["law"] for r in rows} != {law}
        or law not in limits.LAWS
    ):
        raise ValueError("Incomplete paired approaches")
    if law == "standard":

        def pick(items):
            return {key(r): r for r in items if r["policy"] == model and r["source"] == SOURCE}

        ref = pick(transfer.budget.read())
        personal = pick(equal_speed.read())
        timed = {
            transfer.key(r): r
            for r in read(transfer.FILE)
            if r["policy"] == model and r["phase"] == "pcar"
        }
        if len(timed) != 55 or ref.keys() != given.keys() or personal.keys() != given.keys():
            raise ValueError("Mismatched archived drivers")
    for item in rows:
        k = key(item)
        accepted = co.accepted(given[k])
        opts = set(item) - set(KEY) - {"law"}
        if opts != (set(fixed.METHODS) if accepted else set()):
            raise ValueError("Mismatched stopping outcomes")
        if not accepted:
            continue
        for rule in opts:
            data = item[rule]
            limits.values(data)
            first = limits.bt.decode(data["by_eight"])
            if np.any(first & ~limits.bt.decode(data["strike"])):
                raise ValueError("A contact before 8 s must count over 120 s")
        if item["ten"] != item[item["fog"][-2:]]:
            raise ValueError("Advice differs from the corresponding fixed limit")
        if law == "standard":
            for code in LEVELS:
                target = ref[k]["profiles"][code]
                if 200 - int(item[code]["strike"], 16).bit_count() != target["no_contact"]:
                    raise ValueError("Contact count differs from the fixed-limit replay")
            event = timed[transfer.key(given[k])]["start"]
            if (
                event["any_contact"] != item["ten"]["strike"]
                or event["immediate"] != item["ten"]["conflict"]
            ):
                raise ValueError("Timing controls differ")
            ids = np.flatnonzero(~limits.bt.decode(item["fixed"]["strike"])).tolist()
            if ids != personal[k]["contact_free"]:
                raise ValueError("Personal speed limits differ")


def results(items, baseline):
    q = [r for r in items if "ten" in r]
    out = dict(pairs=len(items) * 200, replays=len(q) * 200)
    if not q:
        return out
    vals = {}
    for rule in fixed.METHODS:
        count = sum(200 - int(r[rule]["strike"], 16).bit_count() for r in q)
        early = sum(int(r[rule]["by_eight"], 16).bit_count() for r in q)
        meters = float(np.mean([r[rule]["meters"] for r in q]))
        vals[rule] = dict(
            meters=meters, successes=count, success_percent=100.0 * count / out["pairs"], by_eight=early
        )
    point = np.array([(z["meters"], z["success_percent"]) for z in vals.values()])
    out["estimates"] = vals
    for i, name in enumerate(("at_least_as_far", "at_least_as_successful")):
        out[name] = fixed.contrast(point, point[None], i, 1 - i)
        out[name].pop("interval", None)
        out[name].pop("infeasible_draws")
        # Use the original pooled probabilities unchanged on both recording sessions.
        mix = baseline[name]["mixture"]
        out["original_" + name] = {
            z: float(sum(w * vals[k][z] for k, w in mix.items())) for z in ("meters", "success_percent")
        }
    return out


def report(data, records):
    reference = limits.read()
    limits.validate(reference, records, co.POLICIES)
    if len(data) != 440:
        raise ValueError("Expected two driver models and 220 approaches")
    output = {}
    for law in limits.LAWS:
        pooled = fixed.compare([r for r in reference if r["law"] == law], draws=0)
        rows = [r for r in data if r["law"] == law]
        group = {}
        for model in co.POLICIES:
            cases = [r for r in rows if r["policy"] == model]
            validate(cases, records, model, law)
            group[model] = results(cases, pooled)
        group["all"] = results(rows, pooled)
        for i, streets in enumerate(roads.SESSIONS, 1):
            group["session_" + str(i)] = results([r for r in rows if r["street"] in streets], pooled)
        output[law] = group
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    source = co.read()
    data = read()
    result = report(data, source)
    if args.simulate:
        idx = {(r["law"], key(r)): r for r in data}
        for model in co.POLICIES:
            for record in transfer.select(source, SOURCE, model):
                for law in limits.LAWS:
                    sim = simulate(record, law)
                    old = idx[law, key(record)]
                    if sim.keys() != old.keys():
                        raise ValueError("Incomplete replay")
                    if "ten" in sim:
                        for opt in fixed.METHODS:
                            limits.compare(old[opt], sim[opt])
                            if old[opt]["by_eight"] != sim[opt]["by_eight"]:
                                raise ValueError("Contact timing changed")
    print(json.dumps(result, indent=2, allow_nan=False))
