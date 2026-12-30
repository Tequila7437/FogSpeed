"""Check the effect of contacts during each travel window.

Run python3 -m fogspeed.travel_bounds with the published motion records.
Add --simulate to repeat all trajectories up to eight seconds.
"""

import argparse
import gzip
import json
import numpy as np
from . import travel_transfer as transfer

fixed, lm = transfer.fixed, transfer.limits
FILE = lm.co.RESULTS / "travel_bounds.jsonl.gz"
SOURCES = ("nuScenes", "PandaSet")
WINDOWS = (4, 8)


def measure(state, x, start_speed, desired):
    """Give a fixed rule the speed ceiling for all ten drivers if one strikes another."""
    traj = state["traj"]
    if len(traj) != 160 or x.shape != (200, 10):
        raise ValueError("Expected 160 updates of 200 platoons")
    cap = np.maximum(start_speed, desired)
    if cap.shape != (200, 10) or not np.all(np.isfinite(cap)):
        raise ValueError("Invalid speed ceiling")
    first = np.where(np.isfinite(state["t_crash"]), state["t_crash"], np.inf).min(axis=1)
    when = np.rint(np.where(np.isfinite(first), 20.0 * first, 0.0)).astype(int)
    if (
        np.any(when < 0)
        or np.any(when > 160)
        or not np.allclose(np.where(when > 0, when / 20.0, np.inf), first, rtol=0, atol=1.0e-9)
    ):
        raise ValueError("Invalid time of contact")
    displacements = np.array([xx for _, xx, _, _ in traj]) - x
    times = np.arange(1, 161) * 0.05
    if (
        not np.allclose([t for t, *_ in traj], times, rtol=0.0, atol=1.0e-9)
        or not np.isfinite(displacements).all()
        or np.any(displacements < -1.0e-8)
        or np.any(displacements > times[:, None, None] * cap + 1.0e-8)
    ):
        raise ValueError("Invalid displacement or speed bound")
    row = {"first": int(np.min(when[when > 0])) if when.any() else None}
    for s in WINDOWS:
        tick = s * 20
        hit = (when > 0) & (when <= tick)
        travelled = displacements[tick - 1].mean(axis=1)
        end = np.where(hit, when, tick) - 1
        cutoff = displacements[end, np.arange(200), :].mean(axis=1)
        upper = np.where(hit, cap.mean(axis=1) * s, travelled)
        row[str(s)] = dict(
            early=lm.bt.encode(hit),
            mean=float(travelled.mean()),
            stopped=float(cutoff.mean()),
            ceiling=float(upper.mean()),
        )
    return row, travelled


def replay(source, r, ref, names=fixed.METHODS):
    if transfer.key(r) != transfer.key(ref) or ref["law"] not in lm.LAWS or source not in SOURCES:
        raise ValueError("Invalid match")
    if (source, r["phase"], r["arm"]) not in (("nuScenes", "delay", "tight"), ("PandaSet", "pcar", "g8")):
        raise ValueError("Mismatched detection setting")
    rule = lm.speeds if source == "nuScenes" else transfer.parameters
    out = {k: ref[k] for k in transfer.KEY}
    law = ref["law"]
    out.update(law=law, source=source)
    if lm.co.accepted(r) != ("ten" in ref):
        raise ValueError("Incorrect qualifying stop")
    if "ten" not in ref:
        return out
    visibility = int(r["fog"][-2:])
    fp, p, x, v = lm.law.initial(source, visibility, law)
    engine = lm.law.simulator().D if law == "standard" else lm.law.engine()
    full = lm.law.lead_path(r)
    if len(r["v"]) < 80:
        end = 2 * len(r["v"]) + 2
        if source != "PandaSet" or r["outcome"] != "stopped" or np.max(np.abs(full[1][end:])) > 1.0e-9:
            raise ValueError("Short record without a stationary vehicle")
    track = tuple(u[:161] for u in full)
    if len(track[0]) != 161 or not track[-1].all():
        raise ValueError("Missing leader during the travel window")
    for name in names:
        params = rule(fp, visibility, name)
        if p["delta"] < 1.0 or 0.05 * p["a"] * p["delta"] >= params["v0"].min():
            raise ValueError("Unbounded free acceleration step")
        state = engine.simulate(
            track, params, idm=p, x_init=x.copy(), v_init=v.copy(), model="idm", keep_traj=200
        )
        if engine.init_state_mismatch(state["init_aware"], x, track, params["rvis"], p["L"]):
            raise ValueError("Gaps changed at initialization")
        result, traveled = measure(state, x, v, params["v0"])
        np.testing.assert_allclose(traveled, ref[name]["meters"], rtol=0.0, atol=1.0e-8)
        if "by_eight" in ref[name] and ref[name]["by_eight"] != result["8"]["early"]:
            raise ValueError("Early contacts disagree with the original comparison")
        out[name] = result
    return out


def contrast(pairs, seconds, generous):
    """Optimize the fixed choice for the original 120 s success endpoint."""
    retained = [(row, ref) for row, ref in pairs if "ten" in row]
    if not retained:
        return dict(pairs=200 * len(pairs), replays=0)
    target = str(seconds)
    metrics = {}
    for name in fixed.METHODS:
        field = ("stopped" if name == "ten" else "ceiling") if generous else "mean"
        meters = float(np.mean([r[name][target][field] for r, ref in retained]))
        n = sum(200 - int(ref[name]["strike"], 16).bit_count() for r, ref in retained)
        hits = sum(int(r[name][target]["early"], 16).bit_count() for r, ref in retained)
        metrics[name] = dict(meters=meters, success_percent=n / (2.0 * len(pairs)), by_end=hits)
    raw = np.array([(val["meters"], val["success_percent"]) for val in metrics.values()])
    best = fixed.contrast(raw, raw[None], 0, 1)
    for item in ("infeasible_draws", "interval"):
        best.pop(item, None)
    return dict(
        pairs=200 * len(pairs), replays=200 * len(retained), estimates=metrics, at_least_as_far=best
    )


def validate(row, ref, origin):
    if set(row) != set(transfer.KEY) | {"source", "law"} | (
        set(fixed.METHODS) if "ten" in ref else set()
    ):
        raise ValueError("Missing or repeated conditions")
    if row["law"] != ref["law"] or row["source"] != origin or transfer.key(row) != transfer.key(ref):
        raise ValueError("Metadata differs")
    if "ten" not in ref:
        return
    for name in fixed.METHODS:
        first = row[name]["first"]
        prev = 0
        for s in WINDOWS:
            n = row[name][str(s)]
            if (
                len(n["early"]) != 50
                or not 0 <= n["stopped"] <= n["mean"] + 1.0e-8 <= n["ceiling"] + 2.0e-8
            ):
                raise ValueError("Invalid distance bound")
            hits = int(n["early"], 16)
            if prev & ~hits or hits & ~int(ref[name]["strike"], 16):
                raise ValueError("Non-nested contacts")
            if bool(hits) != (first is not None and 0 < first <= s * 20):
                raise ValueError("Inconsistent first contact")
            prev = hits
        d = row[name]["8"]
        if abs(d["mean"] - np.mean(ref[name]["meters"])) > 1.0e-8:
            raise ValueError("Changed mean travel distance")
        if "by_eight" in ref[name] and d["early"] != ref[name]["by_eight"]:
            raise ValueError("Changed eight-second contact count")


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(s) for s in stream]


def report(data, simulate=False):
    rows = lm.co.read()
    output = {}
    if len(data) != 1080 or any(z["source"] not in SOURCES or z["law"] not in lm.LAWS for z in data):
        raise ValueError("Expected two driver models for 540 approaches")
    for src in SOURCES:
        lookup = lm.read() if src == "nuScenes" else transfer.read()
        choose = lm.tr.select if src == "nuScenes" else lambda rs, m: transfer.transfer.select(rs, src, m)
        base = {transfer.key(r): r for m in lm.co.POLICIES for r in choose(rows, m)}
        if len(base) != (320 if src == "nuScenes" else 220):
            raise ValueError("Wrong number of approaches")
        for law in lm.LAWS:
            ref = {transfer.key(r): r for r in lookup if r["law"] == law}
            sample = [r for r in data if r["source"] == src and r["law"] == law]
            keys = {transfer.key(r) for r in sample}
            if len(sample) != len(keys) or keys != set(ref) or keys != set(base):
                raise ValueError("Incomplete population or duplicate case")
            pairs = []
            for r in sample:
                k = transfer.key(r)
                validate(r, ref[k], src)
                if simulate:
                    item = replay(src, base[k], ref[k])
                    for rule in fixed.METHODS if "ten" in r else ():
                        for s in ("4", "8"):
                            if (
                                r[rule][s]["early"] != item[rule][s]["early"]
                                or r[rule]["first"] != item[rule]["first"]
                            ):
                                raise ValueError("Changed contacts")
                            for metric in ("mean", "stopped", "ceiling"):
                                if abs(r[rule][s][metric] - item[rule][s][metric]) > 1.0e-8:
                                    raise ValueError("Changed distance")
                pairs.append((r, ref[k]))
            group = output.setdefault(src, {}).setdefault(law, {})
            for model in (*lm.co.POLICIES, "all"):
                batch = [(x, y) for x, y in pairs if model == "all" or x["policy"] == model]
                earliest = [
                    r[name]["first"]
                    for r, _ in batch
                    if "ten" in r
                    for name in fixed.METHODS
                    if r[name]["first"] is not None
                ]
                group[model] = {"first_seconds": min(earliest) / 20.0 if earliest else None}
                for s in WINDOWS:
                    for generous in (False, True):
                        key = str(s) + ("_bound" if generous else "_observed")
                        group[model][key] = contrast(batch, s, generous)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), indent=2, allow_nan=False))
