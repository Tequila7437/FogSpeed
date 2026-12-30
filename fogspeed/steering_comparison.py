"""Compare encoder distillation and steering assistance on identical drives."""

from collections import Counter
from itertools import product
import json
import math

from . import cohort, metrics, records, repair


def reference(archive, policy, calibrated):
    """Read only the runs with the safety layer on."""
    suite = "transfer_calibrated" if calibrated else "transfer_panda"
    fog = ("LF20", "LF40") if calibrated else ("S10", "S20", "S40")
    seed = "K" if calibrated else "A"
    plan = set(product(cohort.PANDASET, ("nl",), fog, (seed,)))
    arms = {"layer": "native", "distilled_layer": "encoder"}
    cases = {key: {} for key in plan}
    for sample in archive:
        if (
            sample.suite != suite
            or sample.policy != policy
            or sample.kind != "nl"
            or sample.arm not in arms
        ):
            continue
        name = arms[sample.arm]
        if sample.pair not in cases or name in cases[sample.pair]:
            raise ValueError("Repeated or unexpected archived drive")
        row = dict(
            street=sample.street,
            kind="nl",
            phase="fog",
            fog=sample.fog,
            seed=sample.seed,
            outcome=sample.outcome,
            v=sample.speed,
        )
        event = cohort.events(row)
        old = metrics.events(sample, transfer=True)
        if (event["lateral"], event["failure"]) != (old["lateral"], old["speed_failure"]):
            raise ValueError("Archive and matched definitions disagree")
        cases[sample.pair][name] = row
    if any(set(x) != set(arms.values()) for x in cases.values()):
        raise ValueError("Missing archived drive")
    return cases


def add_steering(cases, original, assisted):
    """Use the original LTF with the layer as the common control."""
    remaining = set(cases)
    for trial in original:
        if trial["phase"] != "fog" or trial["policy"] != "ltf" or trial["arm"] != "g8":
            continue
        key = cohort.identity(trial)[:-1]
        if key not in remaining:
            raise ValueError("Unexpected LTF reference")
        old = cases[key]["native"]
        if (
            trial["outcome"] != old["outcome"]
            or len(trial["v"]) != len(old["v"])
            or any(not math.isclose(a, b, abs_tol=1e-6, rel_tol=0) for a, b in zip(trial["v"], old["v"]))
            or cohort.events(trial) != cohort.events(old)
        ):
            raise ValueError("The two experiments have different controls")
        remaining.remove(key)
    if remaining:
        raise ValueError("Incomplete controls")
    for row in assisted:
        if row["policy"] != "ltf":
            continue
        key = cohort.identity(row)[:-1]
        if (
            row["phase"] != "fog"
            or row["arm"] != "turn"
            or key not in cases
            or "assist" in cases[key]
            or not row["v"]
            or row["v"][0] != 10
        ):
            raise ValueError("Unmatched steering run")
        cases[key]["assist"] = row
    if any("assist" not in x for x in cases.values()):
        raise ValueError("Missing assisted drive")


def describe(cases, names):
    count = {name: Counter() for name in names}
    exits = Counter()
    by_street = {}
    for key in sorted(cases):
        group = cases[key]
        if set(group) != set(names):
            raise ValueError("Missing or unexpected configuration")
        pattern = []
        for name in names:
            event = cohort.events(group[name])
            count[name].update(event)
            if event["lateral"]:
                pattern.append(name)
        label = "+".join(pattern) if pattern else "none"
        exits[label] += 1
        by_street.setdefault(key[0], {})[key[2]] = label
    if "assist" in names:
        restored = exits["native"]
        replaced = exits["native+assist"]
        extra = dict(encoder_recoveries=restored + replaced, also_recovered_by_assistance=restored)
    else:
        extra = {}
    return dict(
        runs=len(cases), totals=count, lateral_failures=exits, failed_by_street=by_street, **extra
    )


def summarize(archive, original, assisted):
    archive = list(archive)
    result = {}
    for policy in ("uniad", "ltf"):
        x = reference(archive, policy, True)
        result[policy + "_calibrated"] = describe(x, ("native", "encoder"))
    y = reference(archive, "ltf", False)
    add_steering(y, original, assisted)
    result["ltf_conventional"] = describe(y, ("native", "encoder", "assist"))
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(records.runs(), cohort.read(), repair.read()), allow_nan=False, indent=2))
