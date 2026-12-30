"""Replay the steering test in calibrated fog or the original PandaSet comparison.

Example: python experiments/paired_steering.py uniad 021 nl LF20 R68 turn
Use --execute after preparing the data and the distilled steering weights.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired
from paired import harness, co
from fogspeed import steering as st, repair, steering_speed, steering_brake


def job(model, key):
    uniform = key in set(repair.entries())
    off = key in set(steering_speed.entries())
    approach = key in set(steering_brake.entries())
    if model not in co.POLICIES or (not (uniform or off or approach) and key not in set(st.entries())):
        raise ValueError("No such drive in the paired steering experiment")
    street, kind, fog, seed, arm = key
    phase = "cross" if approach else "fog" if uniform else st.phase_for(street, kind)
    output = harness.OUT / "steering" / model / "_".join(key)
    control = "orig" if off else "g8"
    args = paired.args_for(phase, street, kind, fog, seed, control)
    if model == "alpamayo":
        spec, presets = paired.alpamayo(
            phase, kind, fog, seed if uniform or approach else "K", control, args
        )
        entry = spec["request"]
        requests = {entry: dict(presets[entry])}
        if approach:
            spec = dict(spec, client="alpamayo_control", server="alpamayo_control.py")
            settings = dict(fixed=0, immediate=0, lat_k=0, ask_every=1, ask_front_only=0)
            if any(requests[entry].get(k, v) != v for k, v in settings.items()):
                raise ValueError("Incompatible observer profile for the steering test")
            requests[entry].update(settings)
        elif not uniform:
            requests[entry]["seed"] = 68042
    else:
        spec, requests = paired.matched_driver(model, control, args, output)
    item = harness.drive(spec, paired.scenario(street, kind, fog), requests, output)
    item["identity"] = dict(policy=model, phase="steering", **dict(zip(co.KEYS, key)))
    item["steering"] = "native" if arm in ("g8", "orig") else "distilled"
    if arm in ("turn", "path"):
        weights = harness.OUT / "train_ltf/ltf_dl3_ft.pth"
        item["requires"].append(str(weights))
        item["visual_controller"] = [
            harness.LPY,
            "-Bu",
            str(harness.CLIENTS / "steering_server.py"),
            "--weights",
            str(weights),
            "--navsim",
            str(harness.LIB / "NAVSIM"),
        ]
    return item


def main():
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("model", choices=co.POLICIES)
    opt.add_argument("key", nargs="*", metavar="ID")
    opt.add_argument("--execute", action="store_true")
    choices = opt.add_mutually_exclusive_group()
    choices.add_argument(
        "--no-layer", action="store_true", help="List the 84 calibrated-fog drives with the layer off"
    )
    choices.add_argument(
        "--approach", action="store_true", help="Revisit 80 paired approaches with steering assistance"
    )
    choices.add_argument(
        "--uniform", action="store_true", help="List the 33 additional conventional-fog drives"
    )
    args = opt.parse_args()
    if not args.key and not args.execute:
        for key in (
            steering_brake.entries()
            if args.approach
            else repair.entries()
            if args.uniform
            else steering_speed.entries()
            if args.no_layer
            else st.entries()
        ):
            print(args.model, *key)
        return
    if len(args.key) != 5:
        opt.error("Expected street kind fog seed arm")
    if args.approach and tuple(args.key) not in set(steering_brake.entries()):
        opt.error("Expected a main-test approach")
    if args.uniform and tuple(args.key) not in set(repair.entries()):
        opt.error("Expected a conventional-fog steering drive")
    if args.no_layer and tuple(args.key) not in set(steering_speed.entries()):
        opt.error("Expected a drive without the layer")
    spec = job(args.model, tuple(args.key))
    if args.execute:
        harness.execute(spec)
    else:
        print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
