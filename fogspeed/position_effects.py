"""Compare the same pairs of approaches after grouping linked records."""

from collections import defaultdict
import json
import numpy as np
from . import cohort as co
from . import following as ff
from .exposure import pairs_ci


def compare(rows, left="g8", right="late2", rule="log", draws=10000):
    if left == right or len({r["policy"] for r in rows}) != 1:
        raise ValueError("Specify two conditions and one policy")
    paired = defaultdict(dict)
    for r in rows:
        if r["kind"] == "st" and r["arm"] in (left, right):
            key = r["street"], r["fog"], r["seed"]
            if r["arm"] in paired[key]:
                raise ValueError("Repeated run")
            paired[key][r["arm"]] = r["stop"]
    if len(paired) != 80 or any(len(arms) != 2 for arms in paired.values()):
        raise ValueError("Expected the 80 matched approaches")
    scenes = list(co.NUSCENES)
    n = np.zeros(len(scenes), int)
    counts = np.zeros((len(scenes), 2, 2, 10), int)
    for key, arms in paired.items():
        if arms[left] is None or arms[right] is None:
            continue
        i = scenes.index(key[0])
        n[i] += 1
        for j, arm in enumerate((left, right)):
            for k, field in enumerate(("conflict", "contact")):
                counts[i, j, k] += np.asarray(arms[arm][field])
    result = dict(shared=int(n.sum()))
    for k, field in enumerate(("conflict", "contact")):
        raw = counts[:, :, k]

        def get(x, weight=1):
            return pairs_ci(n * weight * 200, x[:, 0], x[:, 1], scenes, rule, draws)

        result[field] = [get(raw[:, :, j]) for j in range(10)] + [get(raw[:, :, 1:].sum(axis=2), 9)]
    return result


def summarize(rows, models=co.POLICIES, draws=10000):
    return {m: compare([r for r in rows if r["policy"] == m], draws=draws) for m in models}


if __name__ == "__main__":
    print(json.dumps(summarize(ff.read()), allow_nan=False, indent=2))
