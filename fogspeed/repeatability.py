"""Check UniAD repeatability without adding any test drives to the comparison."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math

from . import cohort as co, steering, steering_speed

PATH = co.RESULTS / "steering_repeats.jsonl.gz"
DRIVE = ("lateral", "stop", "fast", "failure", "clean", "assessed")
APPROACH = ("collision", "lateral", "front", "near")
DIFFERENCES = (
    "plan",
    "through_step_4",
    "through_step_10",
    "initial_acceleration",
    "initial_steering_rate",
    "speed",
)


def read(path):
    with gzip.open(path, "rt") as source:
        return [json.loads(line) for line in source]


def numerical(delta):
    if set(delta) != set(DIFFERENCES) or not all(
        type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in delta.values()
    ):
        raise ValueError("Invalid absolute differences")
    if delta["initial_acceleration"] > delta["through_step_4"]:
        raise ValueError("Initial acceleration exceeds the five-step maximum")
    return delta["plan"] == 0 and delta["through_step_4"] < 1e-6 and delta["through_step_10"] < 1e-3


def categories(kind):
    if kind not in ("nl", "st"):
        raise ValueError("Unknown driving task")
    return DRIVE if kind == "nl" else APPROACH


def follower_counts(row):
    if row["kind"] == "st":
        return {k: row[k] for k in ("first_free", "first_hold", "all_free")}
    return {"rear_" + k: v for k, v in row.get("followers", {}).items()}


def verify(rows, simulate=False):
    if any(r["policy"] != "uniad" for r in rows):
        raise ValueError("Only UniAD has a second execution")
    layer = [r for r in rows if r["arm"] in steering.ARMS]
    extra = [r for r in rows if r["arm"] in ("orig", "path")]
    if len(layer) + len(extra) != len(rows):
        raise ValueError("Unknown steering condition")
    steering.check(layer, models=("uniad",))
    steering_speed.combine(layer, extra, models=("uniad",), simulate=simulate)
    if simulate:
        for r in layer:
            if (
                r["kind"] == "st"
                and r["fog"] == "LF40"
                and any(r[k] != x for k, x in co.joint(r).items())
            ):
                raise ValueError("Follow-up simulation changed")


def count(left, right, delta):
    if co.identity(left) != co.identity(right) or left["phase"] != right["phase"]:
        raise ValueError("The two runs do not have the same input condition")
    speeds = list(zip(left["v"], right["v"]))
    if not speeds or not all(math.isfinite(v) and v >= 0 for pair in speeds for v in pair):
        raise ValueError("Missing or invalid speed")
    if not math.isclose(max(abs(a - b) for a, b in speeds), delta["speed"], abs_tol=1e-9, rel_tol=1e-10):
        raise ValueError("Speed difference does not match the traces")
    flags = Counter(
        runs=1,
        early_mismatch=int(not numerical(delta)),
        outcome_disagreement=int(left["outcome"] != right["outcome"]),
    )
    original, repeat = co.events(left), co.events(right)
    events = categories(left["kind"])
    a, b = follower_counts(left), follower_counts(right)
    if a.keys() != b.keys():
        raise ValueError("Different follower measurements")
    flags["any_disagreement"] = int(any(original[q] != repeat[q] for q in events))
    flags["traffic_disagreement"] = int(a != b)
    for field in (*events, *a):
        x, y = (a[field], b[field]) if field in a else (original[field], repeat[field])
        flags["first_" + field] = int(x)
        flags["repeat_" + field] = int(y)
        flags["changed_" + field] = int(x != y)
    return flags


def compare(first, second, simulate=False):
    verify(first)
    verify([r["drive"] for r in second], simulate=simulate)
    records = {co.identity(r): r for r in first}
    if len(first) != len(records) or len(records) != len(second):
        raise ValueError("Nonunique primary records")
    counts = defaultdict(Counter)
    maxima = Counter()
    overall = Counter()
    for item in second:
        r = item["drive"]
        delta = item["difference"]
        w = count(records.pop(co.identity(r)), r, delta)
        counts[r["kind"] + "/" + r["arm"]].update(w)
        overall.update(w)
        for k, v in delta.items():
            maxima[k] = max(v, maxima[k])
    if records:
        raise ValueError("Unpaired drives")
    return {
        "counts": dict(counts),
        "max_absolute_difference": dict(maxima),
        "checks": {
            k: overall[k]
            for k in (
                "runs",
                "early_mismatch",
                "outcome_disagreement",
                "any_disagreement",
                "traffic_disagreement",
            )
        },
    }


UNIFORM_PATH = co.RESULTS / "steering_control_check.jsonl.gz"


def conventional(first, second, simulate=False):
    """Compare the archived 33 controls with a second execution under the steering test runner."""
    from .repair import distance

    required = {(s, "nl", fog, "A", "g8") for s in co.PANDASET for fog in ("S10", "S20", "S40")}

    def index(rows):
        by_key = {co.identity(r): r for r in rows}
        if set(by_key) != required or len(rows) != len(required):
            raise ValueError("Missing or repeated conventional-fog control")
        for r in rows:
            if r["phase"] != "fog" or r["policy"] != "uniad" or r["v"][0] != 10:
                raise ValueError("Unexpected policy, input speed or duration")
            if r["fog"] == "S20":
                if set(r["followers"]) != {"hold", "brake", "leave", "full"}:
                    raise ValueError("Missing follower measurements")
                if simulate and r["followers"] != co.followers(r):
                    raise ValueError("Follower counts disagree with simulation")
            elif "followers" in r:
                raise ValueError("Unexpected follower measurements")
        return by_key

    original = index(first)
    rerun = index([item["drive"] for item in second])
    checks = Counter()
    maxima = Counter()
    for item in second:
        right = item["drive"]
        delta = item["difference"]
        changes = count(original[co.identity(right)], right, delta)
        checks.update(changes)
        for k, v in delta.items():
            maxima[k] = max(maxima[k], v)
    return {
        "checks": dict(checks),
        "max_absolute_difference": dict(maxima),
        "distance_m": [
            math.fsum(distance(t) for t in data.values()) / len(data) for data in (original, rerun)
        ],
    }


def sensitivity(layer, extra, executions, simulate=False):
    """Replace the entire UniAD block once. Keep all three other policies and original pairings."""
    original = [r for r in layer + extra if r["policy"] == "uniad"]
    check = compare(original, executions, simulate=simulate)
    if check["checks"]["runs"] != 252:
        raise ValueError("Expected a second execution of every UniAD condition")
    other = [item["drive"] for item in executions]
    index = {co.identity(r): r for r in other}

    def substitute(rows):
        return [r if r["policy"] != "uniad" else index[co.identity(r)] for r in rows]

    report = {}
    for label, group, comparison in (
        ("first", layer, extra),
        ("repeat", substitute(layer), substitute(extra)),
    ):
        initial = steering.compare(group)
        interaction = steering_speed.compare(group, comparison)
        trial = {}
        for model in co.POLICIES:
            lateral = initial[model]["nl"]["contrasts"]["lateral"]
            summary = {
                "lateral": {
                    "difference": lateral["change"],
                    "counts": [initial[model]["nl"]["totals"][key]["lateral"] for key in steering.ARMS],
                    "p": lateral["permutation"],
                    "adjusted": lateral["adjusted_permutation"],
                }
            }
            for kind, key in (("traffic", "rear_hold"), ("st", "joint")):
                values = interaction[model][kind]["contrasts"][key]
                contrast = values["shared"]
                summary[key] = {
                    "difference": contrast["change"],
                    "p": contrast["permutation"],
                    "adjusted": contrast["holm"],
                    "interaction": values["interaction"],
                }
            trial[model] = summary
        report[label] = trial
    return report


ADDITIONAL_PATH = co.RESULTS / "steering_additional_check.jsonl.gz"


def match_additional(first, second):
    """Keep a single pair of executions for each added drive."""
    keys = {co.identity(row): row for row in first}
    if len(keys) != len(first) or len(second) != len(first):
        raise ValueError("Missing or duplicate controls")
    stats = Counter()
    maxima = Counter()
    for item in second:
        new = item["drive"]
        key = co.identity(new)
        if key not in keys or new["policy"] != "uniad":
            raise ValueError("Mismatched drive or policy")
        values = item["difference"]
        stats.update(count(keys.pop(key), new, values))
        for k, v in values.items():
            maxima[k] = max(maxima[k], v)
    if keys:
        raise ValueError("Unpaired UniAD drives")
    return {"checks": dict(stats), "max_absolute_difference": dict(maxima)}


def additional(base, conventional_drives, approaches, repeated, control, simulate=False):
    """Recheck 33 PandaSet drives and 80 nuScenes approaches with steering assistance."""
    from . import repair, steering_brake

    result = {}
    new_controls = [item["drive"] for item in control]
    archived = [r for r in base if r["policy"] == "uniad" and r["phase"] == "fog" and r["arm"] == "g8"]
    result["native"] = conventional(archived, control, simulate=simulate)
    if len(repeated) != 113:
        raise ValueError("Expected 33 empty drives and 80 approaches")
    merged = [
        r for r in base if not (r["policy"] == "uniad" and r["phase"] == "fog" and r["arm"] == "g8")
    ]
    merged += new_controls
    for name, phase, task, primary, method in (
        ("empty", "fog", "nl", conventional_drives, repair),
        ("approaches", "cross", "st", approaches, steering_brake),
    ):
        originals = [r for r in primary if r["policy"] == "uniad"]
        rows = [item for item in repeated if item["drive"]["phase"] == phase]
        if len(rows) != len(originals) or any(
            item["drive"]["arm"] != "turn" or item["drive"]["kind"] != task for item in rows
        ):
            raise ValueError("Unexpected task or steering mode")
        values = match_additional(originals, rows)
        second = [item["drive"] for item in rows]
        if simulate:
            for r in second:
                if task == "st":
                    if any(r[k] != v for k, v in co.joint(r).items()):
                        raise ValueError("Follower counts differ for a repeated stop")
                elif r["fog"] == "S20" and r.get("followers") != co.followers(r):
                    raise ValueError("Follower counts differ for a repeated drive")
        combined = [r for r in primary if r["policy"] != "uniad"] + second
        settings = [("first", base, primary), ("repeat", base, combined)]
        if phase == "fog":
            settings.append(("repeat_both", merged, combined))
        for key, pool, records in settings:
            trial = method.compare(pool, records)
            x = trial["uniad"]
            measurement = x["contrasts"]["lateral"]
            values[key] = {
                "g8": x["totals"]["g8"],
                "turn": x["totals"]["turn"],
                "p": measurement["permutation"],
                "adjusted": {m: t["contrasts"]["lateral"]["adjusted"] for m, t in trial.items()},
            }
            if task == "st":
                values[key]["transitions"] = x["transitions"]
            else:
                values[key]["distance"] = x["distance"]
                values[key]["changes"] = x["changes"]
        result[name] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate", action="store_true", help="Recompute the repeated follower trajectories"
    )
    parser.add_argument(
        "--conventional", action="store_true", help="Check the 33 conventional-fog controls on PandaSet"
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Recompute paired effects and adjusted probabilities with both executions",
    )
    parser.add_argument(
        "--additional", action="store_true", help="Check the 33 and 80 extra UniAD executions"
    )
    args = parser.parse_args()
    if sum((args.conventional, args.sensitivity, args.additional)) > 1:
        parser.error("Choose one set of repeatability checks")
    if args.additional:
        from . import repair, steering_brake

        result = additional(
            co.read(),
            repair.read(),
            steering_brake.read(),
            read(ADDITIONAL_PATH),
            read(UNIFORM_PATH),
            simulate=args.simulate,
        )
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return
    if args.sensitivity:
        trial = sensitivity(steering.read(), steering_speed.read(), read(PATH), args.simulate)
        print(json.dumps(trial, sort_keys=True, indent=2, allow_nan=False))
        return
    if args.conventional:
        first = [
            r for r in co.read() if r["phase"] == "fog" and r["policy"] == "uniad" and r["arm"] == "g8"
        ]
        print(
            json.dumps(conventional(first, read(UNIFORM_PATH), args.simulate), sort_keys=True, indent=2)
        )
        return
    first = [r for p in (steering.PATH, steering_speed.PATH) for r in read(p) if r["policy"] == "uniad"]
    print(json.dumps(compare(first, read(PATH), args.simulate), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
