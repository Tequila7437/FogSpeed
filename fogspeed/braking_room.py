"""Check braking room at the first report of a stopped car.

Run python -m fogspeed.braking_room. The projection locates the test vehicle
along the stopped car's heading. The stopping calculation uses the shortest
distance between vehicle outlines, exactly as in the recorded braking margin.
"""

from collections import Counter
import gzip
from itertools import product
import json
import math

from . import cohort as co
from .control import braking_distance, target_speed


FILE = co.RESULTS / "first_gap.jsonl.gz"
ARMS = {
    "cross": ("g8",),
    "react": ("observer", "uncapped"),
    "report": ("late1", "late2", "late3"),
    "delay": ("delay", "realtime", "tight"),
}
ORDER = ("g8", *ARMS["report"], *ARMS["delay"], *ARMS["react"])
KEYS = ("policy", "street", "fog", "seed", "arm")
FIELDS = (
    "runs",
    "reports",
    "ahead",
    "instant",
    "reserve",
    "distance",
    "speed",
    "both",
    "qualifying",
    "collisions",
    "reserve_stop",
    "reserve_collision",
    "ahead_stop",
    "ahead_collision",
)


def room(gap, speed, visibility):
    if not all(math.isfinite(x) and x >= 0 for x in (gap, speed)):
        raise ValueError("Invalid speed or gap")
    margin = gap - braking_distance(speed)
    distance = gap + 1.5 >= 0.49 * 0.766 * visibility
    slow = speed <= target_speed(visibility)
    return dict(
        instant=margin >= 0,
        reserve=gap >= 0.5 + 0.6 * speed + braking_distance(speed),
        distance=distance,
        speed=slow,
        both=distance and slow,
    )


def evaluate(row, projection):
    hit = row["outcome"] == "collision_lead"
    stop = co.accepted(row)
    flags = dict.fromkeys(FIELDS, 0)
    flags.update(runs=1, qualifying=int(stop), collisions=int(hit))
    k = row["report"]
    if k is None:
        if projection is not None or row["report_gap"] is not None:
            raise ValueError("Gap without a first report")
        return flags
    if not 0 <= k < len(row["v"]) or projection is None or not math.isfinite(projection):
        raise ValueError("Report without valid geometry")
    flags["reports"] = 1
    if projection <= 0:
        return flags
    gap = row["report_gap"]
    speed = row["v"][k]
    tests = room(gap, speed, int(row["fog"].lstrip("SLF")))
    flags.update(ahead=1, ahead_stop=int(stop), ahead_collision=int(hit))
    flags.update({name: int(ok) for name, ok in tests.items()})
    flags["reserve_stop"] = int(tests["reserve"] and stop)
    flags["reserve_collision"] = int(tests["reserve"] and hit)
    return flags


def key(row):
    return tuple(row[f] for f in KEYS)


def select(rows):
    return [r for r in rows if r["kind"] == "st" and r["arm"] in ARMS.get(r["phase"], ())]


def index(rows, projections):
    expected = set(product(co.POLICIES, co.NUSCENES, co.STOP, "HJ", ORDER))
    table = {key(r): r for r in projections}
    if set(table) != expected or len(table) != len(projections):
        raise ValueError("Duplicate or missing projection")
    out = {}
    for r in select(rows):
        ident = key(r)
        if ident in out or ident not in table or table[ident]["report"] != r["report"]:
            raise ValueError("Mismatched approach or report step")
        out[ident] = evaluate(r, table[ident]["projection"])
    if set(out) != expected:
        raise ValueError("Missing approach")
    return out


def summarize(out):
    common = {k[:-1] for k in out if all(out[(*k[:-1], a)]["ahead"] for a in ORDER[:4])}
    answer = {}
    for m in (*co.POLICIES, "all"):

        def count(arm, paired):
            sums = Counter(dict.fromkeys(FIELDS, 0))
            for k, v in out.items():
                if k[-1] != arm or (m != "all" and k[0] != m):
                    continue
                if paired and k[:-1] not in common:
                    continue
                sums.update(v)
            return dict(sums)

        answer[m] = dict(
            all_runs={a: count(a, False) for a in ORDER},
            common_reports={a: count(a, True) for a in ORDER[:4]},
        )
    return answer


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    print(json.dumps(summarize(index(co.read(), read())), indent=2))
