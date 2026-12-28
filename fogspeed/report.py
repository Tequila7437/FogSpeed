"""Reconstruct the tables from the manifests and time series."""

from collections import Counter
from .control import braking_distance, safe_speed, target_speed
from .metrics import calibration, sign_test, tally
from .records import chamber, runs

LABELS = {
    "original": "Original policy",
    "observer": "Policy + observer",
    "cap": "Speed cap",
    "constant": "Constant history",
    "both": "Cap + constant history",
    "dehaze": "Dark-channel dehazing",
    "depth": "True-depth dehazing",
    "uncapped": "Layer without cap",
    "layer": "Safety layer",
    "distilled": "Distilled",
    "distilled_layer": "Distilled + layer",
    "realtime": "2 Hz observer",
    "delay": "Delayed reports",
    "no_observer": "No observer",
}


def select(records, **kwargs):
    return [r for r in records if all(getattr(r, k) == v for k, v in kwargs.items())]


def original_policies(records):
    for model, policy in [("alpamayo", "Alpamayo 1.5"), ("uniad", "UniAD"), ("ltf", "LTF")]:
        suites = ("clear", "confirmation") if model == "alpamayo" else ("originals",)
        data = [r for r in records if r.suite in suites and r.policy == model and r.arm == "original"]
        yield (
            policy,
            {f: tally(select(data, fog=f)) for f in ("clear", "S40", "S20", "S10", "LF40", "LF20")},
        )


def comparisons(records):
    yield (
        "Confirmation · Alpamayo 1.5",
        select(records, suite="confirmation"),
        ("original", "dehaze", "depth", "cap", "constant", "both", "layer"),
        False,
    )
    yield (
        "Held-out · Alpamayo 1.5",
        select(records, suite="held"),
        ("original", "observer", "both", "uncapped", "layer"),
        False,
    )
    yield (
        "Observer ablation · Alpamayo 1.5",
        [r for r in records if r.suite in ("no_observer", "delay", "realtime")],
        ("no_observer", "delay", "realtime"),
        False,
    )
    yield "PandaSet · Alpamayo 1.5", select(records, suite="panda"), ("original", "layer"), False
    for suite in ("transfer_panda", "transfer_calibrated"):
        light = "conventional" if suite == "transfer_panda" else "calibrated"
        for policy in ("uniad", "ltf"):
            data = select(records, suite=suite, policy=policy)
            arms = ("original", "layer")
            if policy == "ltf" or light == "calibrated":
                arms += ("distilled", "distilled_layer")
            label = "UniAD" if policy == "uniad" else "LTF"
            yield f"PandaSet · {label} · {light}", data, arms, True


def examples(records):
    special = select(records, suite="held", street="scene-0051", fog="LF20", seed="J", kind="st")
    return {r.arm: r for r in special if r.arm in ("observer", "layer")}


def report():
    records = list(runs())
    counts = Counter(r.policy for r in records)
    print(f"{len(records):,} runs · {len(set(r.street for r in records))} streets · {dict(counts)}")
    for v in (10, 20, 40):
        print(
            f"{v:2} m visibility   threshold {safe_speed(v):.2f} m/s   target {target_speed(v):.2f} m/s"
        )
    print("\nReal vs. simulated fog · typical error and tests within a factor of 1.25")
    for mode in ("conventional", "calibrated", "lighting_specific"):
        error, passed, n = calibration(chamber(), mode)
        print(f"{mode:20} {error:5.1%}   {passed}/{n}")
    print("\nOriginal policies on nine empty streets · S conventional · LF calibrated")
    for policy, states in original_policies(records):
        print(f"{policy:16}" + "".join(f"{f:>10}" for f in states))
        for name, metric in [("Needless stop", "stop"), ("Too fast", "fast")]:
            values = ["{}/{}".format(*s[metric]) if metric in s else "–" for s in states.values()]
            print(f"{name:16}" + "".join(f"{v:>10}" for v in values))
    for title, data, arms, transfer in comparisons(records):
        print(f"\n{title}")
        print(
            f"{'Configuration':24}{'Stop':>10}{'Too fast':>10}{'Lateral':>10}{'Collision':>11}{'Speed OK':>11}"
        )
        for arm in arms:
            stats = tally(select(data, arm=arm), transfer=transfer)
            cells = [
                "{}/{}".format(*stats[k]) if k in stats else "–"
                for k in ("stop", "fast", "lateral", "collision")
            ]
            ok = "–"
            if "speed_failure" in stats and stats.get("fast", (0, 0))[1] == stats["speed_failure"][1]:
                failures, n = stats["speed_failure"]
                ok = f"{n - failures}/{n}"
            print(f"{LABELS[arm]:24}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}{cells[3]:>11}{ok:>11}")
    held = select(records, suite="held", kind="st")
    w, l, p = sign_test(select(held, arm="observer"), select(held, arm="layer"), "collision")
    print(f"\nObserver alone vs. layer · fewer collisions on {w} streets, more on {l}, p = {p:.6f}")
    print("\nAt the first report · scene-0051 · calibrated fog · 20 m · seed J")
    for key, r in examples(records).items():
        k = r.first_report
        print(
            f"{LABELS[key]:22} {r.speed[k]:.2f} m/s   {r.gap[k]:.2f} m gap   "
            f"{braking_distance(r.speed[k]):.2f} m braking distance"
        )
