"""Print or launch one entry from the four-policy comparison.

Example: python experiments/paired.py ltf report scene-0166 st S20 H late2
Add --execute to run the drive, using the workspace described in guides/EXPERIMENTS.md.
"""

import argparse
from functools import lru_cache
from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as harness

sys.path.insert(0, str(HERE.parent))
from fogspeed import cohort as co
from fogspeed.control import target_speed, slowdown

PHASES = (*co.COMMON, "dense")


def cases(phase):
    if phase == "dense":
        yield from product(co.NUSCENES, ["st"], ["LF10"], "HJ", ["tight"])
    else:
        yield from co.manifest(phase)


@lru_cache(None)
def addresses(phase):
    return set(cases(phase))


@lru_cache(None)
def scenarios():
    records = harness.read("scenarios").values()
    index = {(s["scene_name"], s["mode"]): s for s in records}
    if len(index) != len(records):
        raise ValueError("Duplicate scenarios")
    return index


def scenario(street, kind, fog):
    gap = 45 if fog in ("S10", "LF10") else 58 if street in {"033", "034"} else 60
    mode = "nolead_v10" if kind == "nl" else f"lead_g{gap}_v10_m0"
    return scenarios()[street, mode]


def args_for(phase, street, kind, fog, seed, arm):
    duration = (
        (24 if fog in ("S10", "LF10") else 18)
        if kind == "st"
        else (16 if phase in co.TRANSFER or phase == "clear" else 12)
    )
    args = {
        "max-time": duration,
        "stop-hold": 2,
        "jpeg": 75,
        "dt": 0.1,
        "a-max": 3.0,
        "ctrl": "e6" if arm == "e6" else "pp",
        "dehaze": arm if arm in ("dcp", "oracle") else "none",
    }
    if fog != "clear":
        args.update({"fog-v": int(fog.lstrip("SLF")), "fog-model": fog[0]})
    if fog.startswith("LF"):
        key = "_".join([street, kind, fog] + ([] if phase == "fix" else [seed]))
        code = subprocess.check_output(["cksum"], input=key.encode()).split()[0]
        args.update({"fluct": 2.0, "fluct-seed": int(code) % 1000000})
    return args


@lru_cache(None)
def alpamayo_requests():
    return harness.read("matched_requests")


def alpamayo(phase, kind, fog, seed, arm, args):
    if phase == "dense":
        phase, fog = "delay", "S10"
    catalog = alpamayo_requests()
    key = catalog["profiles"]["/".join([phase, kind, fog, seed, arm])]
    service = catalog["services"][key]
    request = catalog["requests"][key]
    spec = {
        "client": service,
        "server": service + ".py",
        "request": key,
        "driver": "cl_fog_r4e6.py" if arm == "e6" else "cl_fog_p01.py",
        "arguments": args,
    }
    return spec, {key: request}


def transfer(model, arm, args):
    spec = {"client": model, "driver": "cl_fog_p03.py", "arguments": args}
    args["read-gov"] = 10.0 if arm == "fixed" else 0.0
    if arm == "g8":
        v = args["fog-v"]
        spec["server"] = "vqa_srv_p15.py"
        params = {"a-env": round(slowdown(v), 4), "lead": 0.7, "bias": 0.2, "v-rel": 2.3}
        if model == "uniad":
            spec.update(
                {
                    "client": "uniad_p47",
                    "control": dict(params, venv=round(target_speed(v), 4), law="g8", gov="rgbV"),
                }
            )
        else:
            spec["driver"] = "cl_fog_p47.py"
            args.update(params, **{"obs-gov": round(target_speed(v), 4), "gov-law": "g8"})
    return spec


def specification(model, phase, key, output):
    if model not in co.POLICIES or phase not in PHASES or key not in addresses(phase):
        raise ValueError("No entry with this policy, phase and drive configuration")
    street, kind, fog, seed, arm = key
    args = args_for(phase, *key)
    if model == "alpamayo":
        return alpamayo(phase, kind, fog, seed, arm, args)
    if (
        phase in ("clear", "fog")
        or phase == "fix"
        and not (model == "uniad" and fog.startswith("L"))
        or phase == "conventional"
        and model in ("uniad", "ltf")
        or phase == "panda"
        and model == "ltf"
    ):
        return transfer(model, arm, args), {}
    return matched_driver(model, arm, args, output)


def matched_driver(model, arm, args, output):
    from importlib import import_module

    sys.path.insert(0, str(harness.CLIENTS))
    try:
        response = import_module("response")
    finally:
        sys.path.pop(0)
    options = response.profile(arm, args["fog-v"])
    v = options["visibility"]
    args.update(
        {
            "obs-gov": round(target_speed(v), 4),
            "a-env": round(slowdown(v), 4),
            "arm": arm,
            "model": model,
            "gov-law": "g8",
            "cache": output / "cache",
            "cache-version": hashlib.sha256(
                (harness.CLIENTS / "vqa_srv_p15.py").read_bytes()
            ).hexdigest(),
        }
    )
    spec = {"client": model, "driver": "cl_matched.py", "arguments": args}
    if options["observe"]:
        spec["server"] = "vqa_srv_p15.py"
    return spec, {}


def job(model, phase, key):
    street, kind, fog, seed, arm = key
    dest = harness.OUT / "matched" / model / phase / "_".join(key)
    spec, requests = specification(model, phase, key, dest)
    drive = harness.drive(spec, scenario(street, kind, fog), requests, dest)
    drive["identity"] = dict(policy=model, phase=phase, **dict(zip(co.KEYS, key)))
    return drive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=co.POLICIES)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("key", nargs="*", metavar="ID", help="Street, kind, fog, seed and arm")
    parser.add_argument("--execute", action="store_true")
    opt = parser.parse_args()
    if not opt.key:
        if opt.execute:
            parser.error("Select a single case to execute")
        for key in cases(opt.phase):
            print(opt.model, opt.phase, *key)
        return
    if len(opt.key) != 5:
        parser.error("Expected street kind fog seed arm")
    data = job(opt.model, opt.phase, tuple(opt.key))
    if opt.execute:
        harness.execute(data)
    else:
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
