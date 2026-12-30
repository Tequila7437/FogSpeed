"""Assess dependence among driving clips. Run python -m fogspeed.roads.

Keep each clip's original weight. In a bootstrap draw, move all records on a
shared road or in a common log together. Draw independently within each dataset.
"""

import json
from math import comb
import numpy as np
from . import cohort as co
from . import matched

SAME_ROAD = (("scene-0166", "scene-0254"),)
LOGS = (("scene-0062", "scene-0071"), ("scene-0166", "scene-0167"), ("scene-0411", "scene-0418"))
SESSIONS = (co.PANDASET[:7], co.PANDASET[7:])


def units(streets, rule):
    if rule not in {"scene", "road", "log", "session"}:
        raise ValueError(rule)
    known = co.NUSCENES + co.PANDASET
    left = set(streets)
    if not left or not left.issubset(known):
        raise ValueError("Missing or unknown street")
    label = {s: s for s in known}
    links = () if rule == "scene" else SAME_ROAD
    if rule in {"log", "session"}:
        links += LOGS
    if rule == "session":
        links += SESSIONS
    for link in links:
        members = {label[s] for s in link}
        for s in known:
            if label[s] in members:
                label[s] = min(members)
    return [
        [
            tuple(s for s in source if s in left and label[s] == c)
            for c in sorted({label[s] for s in source if s in left})
        ]
        for source in (co.NUSCENES, co.PANDASET)
    ]


def draw_sums(ids, rule, draws=10000, seed=20261214):
    """Generate multiplicities for every clip using blocks of linked clips."""
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated street")
    rng = np.random.default_rng(seed)
    blocks = units(ids, rule)
    weights = np.zeros((draws, len(ids)), dtype=int)
    for dataset in blocks:
        n = len(dataset)
        if n:
            selected = rng.integers(0, n, size=(draws, n))
            for j, group in enumerate(dataset):
                count = np.sum(selected == j, axis=1)
                for street in group:
                    weights[:, ids.index(street)] = count
    return weights, sum(blocks, [])


def sensitivity(effects, rule="log", draws=10000):
    """Paired differences retain the mean across clips, even with unequal block sizes."""
    ids = [x for x in co.NUSCENES + co.PANDASET if x in effects]
    if len(ids) != len(effects):
        raise ValueError("Unknown case")
    y = np.array([effects[x] for x in ids], dtype=float)
    if not np.isfinite(y).all() or y.ndim != 1:
        raise ValueError("Expected one finite value per clip")
    weights, groups = draw_sums(ids, rule, draws)
    sample = np.zeros(draws)
    for dataset in (co.NUSCENES, co.PANDASET):
        keep = np.array([s in dataset for s in ids])
        if keep.any():
            # Preserve the observed share of clips from each data source.
            block = weights[:, keep]
            sample += keep.mean() * ((block @ y[keep]) / block.sum(axis=1))
    means = [float(np.mean([effects[k] for k in g])) for g in groups]
    lower = sum(v < -1e-12 for v in means)
    upper = sum(v > 1e-12 for v in means)
    n = lower + upper
    tail = sum(comb(n, i) for i in range(min(lower, upper) + 1))
    sign = min(1.0, 2 * tail / 2**n)
    omit = (
        [float(np.mean([effects[k] for k in ids if k not in g])) for g in groups]
        if len(groups) > 1
        else []
    )
    return dict(
        n=len(groups),
        change=float(np.mean(y)),
        lower=lower,
        higher=upper,
        median=float(np.median(means)),
        ci=np.percentile(sample, [2.5, 97.5]).tolist(),
        p=sign,
        omit=omit,
        without_overlap=float(np.mean([v for k, v in effects.items() if k not in SAME_ROAD[0]]))
        if any(k not in SAME_ROAD[0] for k in effects)
        else None,
    )


def adjusted(family, rule, draws):
    estimates = {k: sensitivity(z["by_street"], rule, draws) for k, z in family.items()}
    if any(abs(family[k]["change"] - z["change"]) > 1e-10 for k, z in estimates.items()):
        raise ValueError("The point estimate changed")
    return matched.adjust(estimates)


def compare(records, draws=10000):
    base = matched.compare(records, draws)
    results = {}
    for rule in ("scene", "road", "log", "session"):
        block = {}
        for name in ("failure", "collision", "joint"):
            if name in base:
                block[name] = adjusted(base[name], rule, draws)
        if "followers" in base:
            block["followers"] = adjusted(base["followers"]["hold"], rule, draws)
        if "sensitivity" in base:
            block["timing"] = {
                key: sensitivity(v["joint"]["by_street"], rule, draws)
                for key, v in base["sensitivity"].items()
            }
        results[rule] = block
    return results


if __name__ == "__main__":
    print(json.dumps(compare(co.read()), allow_nan=False, indent=2))
