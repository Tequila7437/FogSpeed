"""Resample the same platoons across every scene and both speed rules."""

import argparse
import gzip
import json
import numpy as np
from . import budget as b
from . import cohort as co
from . import following as ff
from . import roads

RESULT = co.RESULTS / "budget_pairs.jsonl.gz"


def replay(records, source, model):
    sim = b.simulator()
    for r in b.group(records, source, model):
        out = {k: r[k] for k in ff.FIELDS}
        out["source"] = source
        vis = int(r["fog"].lstrip("SLF"))
        if b.accepted(r):
            fp, law, x, v = b.population(source, vis)
            speed = [*r["v"], r["final_speed"]]
            if speed[-1] > 0:
                speed.append(0.0)
            track = sim.S.leader_track(np.arange(len(speed)) * 0.1, speed)
            for name, n in (("single", 1), ("platoon", 10)):
                p = b.ad.desired(fp, b.limit(vis, n))
                state = sim.D.simulate(track, p, idm=law, x_init=x.copy(), v_init=v.copy())
                out[name] = np.flatnonzero(~state["collided"].any(1)).tolist()
        yield out


def matrix(rows, ref, source):
    """One signed difference per scene and platoon, averaging the fog and seed pairs."""
    b.summary(ref, source, draws=5)
    baseline = ff.to_index(ref)
    ix = ff.to_index(rows)
    if set(ix) != set(baseline):
        raise ValueError("Different driving records")
    streets = b.STREETS[source]
    delta = np.zeros((len(streets), 200))
    for k, r in ix.items():
        expected = baseline[k].get("profiles")
        vis = r["fog"].lstrip("SLF")
        i = streets.index(r["street"])
        for label, field, sign in (("single", "single", -1), ("platoon", vis, 1)):
            if expected is None:
                if label in r:
                    raise ValueError("Invalid stop")
                continue
            selected = r[label]
            if not set(selected).issubset(range(200)) or selected != sorted(set(selected)):
                raise ValueError("Platoon identifiers changed")
            if len(selected) != expected[field]["no_contact"]:
                raise ValueError("Different numbers of contact-free platoons")
            delta[i, selected] += sign
    return delta / (len(rows) // len(streets))


def contrast(delta, source, draws=10000):
    streets = b.STREETS[source]
    grouping = "log" if source == "nuScenes" else "scene"
    if delta.shape != (len(streets), 200) or not np.isfinite(delta).all() or np.max(abs(delta)) > 1:
        raise ValueError("Expected a difference for each scene and platoon")
    weights, _ = roads.draw_sums(streets, grouping, draws)
    response = (weights @ delta) / weights.sum(axis=1)[:, None]
    ids = np.random.default_rng(2026122924).integers(0, 200, size=(draws, 200))
    effects = np.take_along_axis(response, ids, axis=1).mean(axis=1)
    return dict(
        change=float(delta.mean()),
        ci=np.percentile(effects, [2.5, 97.5]).tolist(),
        gain=int((delta.mean(axis=0) > 0).sum()),
        loss=int((delta.mean(axis=0) < 0).sum()),
    )


def read():
    with gzip.open(RESULT, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    opts = ap.parse_args()
    values, checks = read(), b.read()
    records = co.read() if opts.simulate else []
    for src in b.STREETS:
        for m in co.POLICIES:

            def subset(data):
                return [r for r in data if r["source"] == src and r["policy"] == m]

            x = subset(values)
            if opts.simulate and ff.to_index(x) != ff.to_index(replay(records, src, m)):
                raise ValueError((src, m))
            print(src, m, contrast(matrix(x, subset(checks), src), src))
