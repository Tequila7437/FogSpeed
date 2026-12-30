"""Compare actual travel and contact at different fixed speed limits.

Run python3 -m fogspeed.limits for paired statistics. Add --simulate to
replay each fixed limit and both following laws from recorded speeds.
"""

import argparse
import gzip
from itertools import product
import json
import numpy as np
from . import following_law as law, travel as tr

co, ff, bt = tr.co, tr.ff, tr.bt
FILE = co.RESULTS / "limits.jsonl.gz"
LAWS = ("standard", "equilibrium")
VIS = ("10", "20", "40")
GRID = tuple(f"{k / 2:.1f}" for k in range(4, 14))
REF = ("fixed", "ten")
RULES = (*REF, *VIS, *GRID)
METRICS = ("travel", "no_contact", "first_free")


def speeds(fp, vis, rule):
    if vis not in (10, 20, 40) or rule not in RULES:
        raise ValueError("Unknown visibility or speed rule")
    if rule in REF:
        return tr.ba.parameters(fp, vis, rule)
    cap = law.budget.limit(int(rule), 10) if rule in VIS else float(rule)
    return law.budget.ad.desired(fp, cap)


def extract(state, x):
    ff.collapse(state)
    y = tr.extract(state, x)
    return dict(
        meters=y["8"],
        strike=bt.encode(state["collided"].any(1)),
        conflict=bt.encode(state["conflict"][:, 0]),
    )


def values(item):
    d = np.array(item["meters"], float)
    if d.shape != (200,) or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid progress at eight seconds")
    return np.stack([d, ~bt.decode(item["strike"]), ~bt.decode(item["conflict"])])


def simulate(row, mode, rules):
    if mode not in LAWS or row["phase"] != "delay" or row["arm"] != "tight" or row["kind"] != "st":
        raise ValueError("Expected recorded approaches with a waypoint limit")
    out = {k: row[k] for k in ff.FIELDS}
    out["law"] = mode
    if not co.accepted(row):
        return out
    if len(row["v"]) < 80:
        raise ValueError("Short approach")
    v = int(row["fog"].lstrip("SLF"))
    fp, model, x, u = law.initial("nuScenes", v, mode)
    engine = law.simulator().D if mode == "standard" else law.engine()
    path = law.lead_path(row)
    for name in rules:
        param = speeds(fp, v, name)
        state = engine.simulate(
            path, param, idm=model, x_init=x.copy(), v_init=u.copy(), model="idm", keep_traj=200
        )
        if engine.init_state_mismatch(state["init_aware"], x, path, param["rvis"], model["L"]):
            raise ValueError("Changed gaps")
        out[name] = extract(state, x)
        del state
    return out


def compare(a, b, tol=1.0e-8):
    for f in ("strike", "conflict"):
        if a[f] != b[f]:
            raise ValueError("Event mismatch")
    np.testing.assert_allclose(a["meters"], b["meters"], atol=tol, rtol=0)


def check_ref(row, travel, advice):
    if row["law"] != "standard":
        raise ValueError("Use the original driver model to check the reference")
    for rule in REF:
        if (rule in row) != (rule in travel) or (rule in row) != (rule in advice):
            raise ValueError("Missing stopping event")
        if rule in row:
            z = advice[rule]
            compare(
                row[rule],
                dict(strike=z["any_contact"], conflict=z["immediate"], meters=travel[rule]["8"]),
            )


def validate(rows, source, models):
    original = ff.to_index(r for m in models for r in tr.select(source, m))
    travel = ff.to_index(tr.read())
    adv = ff.to_index(r for r in tr.ba.read() if r["arm"] == "tight")
    if len(rows) != 2 * len(original) or len(original) != 80 * len(models):
        raise ValueError("Incorrect sample size")
    for mode in LAWS:
        table = ff.to_index(r for r in rows if r["law"] == mode)
        if table.keys() != original.keys():
            raise ValueError("Unpaired drive")
        for key, item in table.items():
            stop = co.accepted(original[key])
            if set(item) - set(ff.FIELDS) - {"law"} != (set(RULES) if stop else set()):
                raise ValueError("Incomplete treatment list")
            if mode == "standard":
                check_ref(item, travel[key], adv[key])
            if stop:
                for name in RULES:
                    values(item[name])
                compare(item["ten"], item[key[3].lstrip("SLF")])


def paired(count, a, b, draws):
    if np.shape(count) != (10,) or not np.sum(count) or a.shape != (10, 200) or a.shape != b.shape:
        raise ValueError("Ten streets and paired platoons required")
    result = tr.estimate(count, np.stack([a, b]), draws)
    block = tr.roads.units(co.NUSCENES, "log")[0]
    sub = (b - a).mean(1)
    total = np.array([sum(sub[co.NUSCENES.index(k)] for k in group) for group in block])
    signs = np.asarray(list(product((-1, 1), repeat=len(block))))
    result["p"] = float(np.mean(abs(signs @ total) >= abs(total.sum()) - 1.0e-10))
    d = sub[count > 0] / count[count > 0]
    result["streets"] = [int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())]
    result["median"] = float(np.median(d))
    return result


def holm(a, b):
    x = np.array([a, b], float)
    return np.maximum(np.minimum(1, 2 * x.min()), x).tolist()


def summarize(rows, draws=0):
    counts = np.zeros((3, 10), int)
    data = {k: np.zeros((3, 10, 200)) for k in RULES}
    for row in rows:
        i = co.NUSCENES.index(row["street"])
        counts[1:, i] += 1
        if "ten" in row:
            counts[0, i] += 1
            for rule in RULES:
                data[rule][:, i] += values(row[rule])
    n = counts.sum(1)
    if not np.all(n > 0):
        raise ValueError("Need a qualifying stop")
    out = dict(approaches=int(n[1]), qualifying=int(n[0]), limits={}, reference={})
    for rule in RULES:
        x = data[rule].sum((1, 2))
        out["limits"][rule] = dict(
            meters=float(x[0] / (200 * n[0])), no_contact=int(x[1]), first_free=int(x[2])
        )
    if draws:
        for rule in (*VIS, "fixed"):
            z = {
                k: paired(counts[j], data[rule][j], data["ten"][j], draws) for j, k in enumerate(METRICS)
            }
            if rule == "20":
                for k, p in zip(METRICS[:2], holm(z["travel"]["p"], z["no_contact"]["p"])):
                    z[k]["adjusted"] = p
            out["reference"][rule] = z
    return out


def report(rows, source, draws=10000):
    validate(rows, source, co.POLICIES)
    result = {}
    for mode in LAWS:
        group = [x for x in rows if x["law"] == mode]
        result[mode] = {"all": summarize(group, draws)}
        for model in co.POLICIES:
            result[mode][model] = summarize([x for x in group if x["policy"] == model])
    return result


def read():
    with gzip.open(FILE, "rt", encoding="utf8") as f:
        return [json.loads(s) for s in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    data = read()
    raw = co.read()
    summary = report(data, raw)
    if args.simulate:
        src = ff.to_index(r for m in co.POLICIES for r in tr.select(raw, m))
        for y in data:
            drive = src[tuple(y[k] for k in ff.FIELDS)]
            out = simulate(drive, y["law"], RULES)
            if set(y) != set(out):
                raise ValueError("Incomplete replay")
            if "ten" in y:
                for h in RULES:
                    compare(y[h], out[h])
    print(json.dumps(summary, indent=2, allow_nan=False))
