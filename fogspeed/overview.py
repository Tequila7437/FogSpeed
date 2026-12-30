"""Compute the paper's main comparisons from the recorded driving and traffic trials."""

from . import cohort, coordination, inventory, metrics, records, risk, timing_curve


def _total(arms, outcome, metric):
    """Aggregate counts with their own eligibility criteria across policies."""
    totals = {}
    for arm in ("orig", "g8"):
        observations = [row[arm][outcome][metric] for row in arms.values()]
        if any(not 0 <= hits <= n for hits, n in observations):
            raise ValueError(f"Invalid event count for {metric}")
        if any(row[arm][outcome][metric][1] != row["orig"][outcome][metric][1] for row in arms.values()):
            raise ValueError(f"Different sample sizes for {metric}")
        totals[arm], totals["n"] = map(sum, zip(*observations))
    return totals


def _timing(data):
    """Keep the number of valid replays separate from all approach and platoon pairs."""
    if data["at_start"][0] * timing_curve.N != data["replays"]:
        raise ValueError("The first offset does not cover the start of every qualifying approach")
    result = {"pairs": data["pairs"], "replays": data["replays"]}
    for label, index in (
        ("entry", 0),
        ("capture", timing_curve.INDEX[0]),
        ("report", timing_curve.INDEX[14]),
    ):
        result[label] = {
            "safe": data["ten"]["success"][index],
            "contact": data["ten"]["contact"][index],
        }
        if sum(result[label].values()) != result["replays"]:
            raise ValueError("Each qualifying replay must contribute exactly one outcome")
    result["standard_at_entry"] = data["standard"]["success"][0]
    return result


def overview():
    counts = inventory.counts()
    rows = cohort.read()
    arms = risk.table(rows)
    models = cohort.POLICIES
    index = coordination.validate(coordination.read(), coordination.select(rows, models), models)
    scores, _ = coordination.matrix(index, models)
    outcome = coordination.rates(scores)
    safe = {
        name.lower(): values[0]
        for name, values in zip(coordination.NAMES, outcome["counts"], strict=True)
    }

    offsets = timing_curve.a.read()
    matrix = timing_curve.matrices(offsets, timing_curve.match(offsets))
    traffic = {
        name: _timing(timing_curve.summarize(offsets, matrix, ids, False, 0))
        for name, ids in timing_curve.sections(offsets)
        if name in ("main", "calibrated")
    }
    main = traffic["main"]
    if (safe["both"], outcome["pairs"]) != (main["entry"]["safe"], main["pairs"]):
        raise ValueError("The two analyses disagree on safe platoon stops")

    chamber = {}
    for name in ("conventional", "calibrated"):
        error, passed, size = metrics.calibration(records.chamber(), name)
        chamber[name] = {"median_error": error, "in_band": passed, "n": size}
    return {
        "drives": counts["all_drives"],
        "per_policy": {model: stats["all"]["total"] for model, stats in counts["by_policy"].items()},
        "chamber": chamber,
        "speed_failures": _total(arms, "empty", "failure"),
        "lateral_failures": _total(arms, "empty", "lateral"),
        "collisions": _total(arms, "approach", "collision"),
        "safe_platoon_stops": safe,
        "traffic": traffic,
    }


def _share(count, size):
    return f"{count:,}/{size:,} ({100 * count / size:.1f}%)"


def display(result):
    n = next(iter(result["per_policy"].values()))
    print(f"FogSpeed | {result['drives']:,} drives across four policies, {n:,} per policy")
    print("Alpamayo 1.5, UniAD, Latent TransFuser and DrivoR")
    print("\nFog chamber | Median sight-distance error")
    for key, value in result["chamber"].items():
        print(f"  {key.capitalize():16} {value['median_error']:.1%} across {value['n']} tests")
    print("\nDriving | Original policy -> safety layer, three cameras at 10 Hz")
    for name, key in (
        ("Speed failures on empty streets", "speed_failures"),
        ("Lateral failures on empty streets", "lateral_failures"),
        ("Collisions with the stopped car", "collisions"),
    ):
        v = result[key]
        print(f"  {name:35} {v['orig']:3} -> {v['g8']:3} of {v['n']}")
    print("\nPlatoons | One camera at 2 Hz with a 0.7 s delay and immediate braking")
    main = result["traffic"]["main"]
    for k, label in (
        ("neither", "Neither"),
        ("layer", "Layer only"),
        ("advice", "Early advice only"),
        ("both", "Both"),
    ):
        print(f"  {label:20} {_share(result['safe_platoon_stops'][k], main['pairs'])} safe stops")
    print("\nAdvice | Same test-vehicle trajectories, first report -> fog entry")
    for key, name in (("main", "Main comparison"), ("calibrated", "Calibrated fog")):
        v = result["traffic"][key]
        print(f"  {name}")
        for field, label, n in (
            ("contact", "Replays with contact", v["replays"]),
            ("safe", "Safe platoon stops", v["pairs"]),
        ):
            print(f"    {label:22} {_share(v['report'][field], n)} -> {_share(v['entry'][field], n)}")
    print("  Only qualifying stops generate replays. Every approach counts toward platoon success.")
