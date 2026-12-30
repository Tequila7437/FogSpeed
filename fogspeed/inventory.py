"""Count matched drives used in the article, excluding replays of the followers.

Run python3 -m fogspeed.inventory to check all six sets of driving records.
The key includes the test phase because the driving horizon can differ
between tests on the same street with the same policy and random seed.
"""

import gzip
import json
from collections import Counter
from itertools import product

from . import cohort as co, repair, steering, steering_brake, steering_speed


def design():
    main = [(phase, key) for phase in co.COMMON for key in co.manifest(phase)]
    dense = product(co.NUSCENES, ("st",), ("LF10",), "HJ", ("tight",))

    def views(cases):
        return [(steering.phase_for(*key[:2]), key) for key in cases]

    return {
        "cohort": main,
        "dense_fog": [("delay", key) for key in dense],
        "steering": views(steering.entries()),
        "steering_speed": views(steering_speed.entries()),
        "steering_uniform": [("fog", key) for key in repair.entries()],
        "steering_stops": [("cross", key) for key in steering_brake.entries()],
    }


def read(name):
    with gzip.open(co.RESULTS / (name + ".jsonl.gz"), "rt") as source:
        for line in source:
            yield json.loads(line)


def counts(records=read):
    seen = set()
    results = {policy: {} for policy in co.POLICIES}
    for file, cases in design().items():
        required = set(product(co.POLICIES, cases))
        if len(required) != len(co.POLICIES) * len(cases) or required & seen:
            raise ValueError("Duplicate entry in the driving protocol")
        seen.update(required)
        tally = Counter()
        for row in records(file):
            policy = row["policy"]
            key = (policy, (row["phase"], co.identity(row)))
            if key not in required:
                raise ValueError(f"{file} has an extra or repeated drive {key}")
            required.remove(key)
            tally[policy, row["kind"]] += 1
        if required:
            raise ValueError(f"{file} lacks {len(required)} drives")
        for policy in co.POLICIES:
            plain, car = (tally[policy, kind] for kind in ("nl", "st"))
            results[policy][file] = dict(no_insert=plain, stopped_car=car, total=plain + car)
    if len({json.dumps(item) for item in results.values()}) != 1:
        raise ValueError("Unequal numbers of drives across policies")
    for files in results.values():
        files["all"] = {
            key: sum(item[key] for item in files.values())
            for key in ("no_insert", "stopped_car", "total")
        }
    total = sum(item["all"]["total"] for item in results.values())
    if total != len(seen):
        raise ValueError("Unclassified driving task")
    return {"by_policy": results, "all_drives": total}


if __name__ == "__main__":
    print(json.dumps(counts(), indent=2))
