"""Score fresh HUGSIM outputs and compare them with the matching release IDs."""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

from experiments.run import OUT
from .metrics import events
from .records import runs


def load_record(reference, path):
    raw = json.loads((path / "run.json").read_text())
    steps = raw["log"]
    final = raw["final"]
    model = "L" if reference.fog.startswith("L") else "S"
    if (
        raw["scenario"]["scene_name"] != reference.street
        or bool(raw["scenario"]["plan_list"]) != (reference.kind == "st")
        or raw["fog_v"] != reference.visibility
        or (reference.visibility is not None and raw["fog_model"] != model)
    ):
        raise ValueError(f"Scenario mismatch for {reference.id}")
    if raw["outcome"] not in {
        "complete",
        "stopped",
        "timeout",
        "off_route",
        "collision_lead",
        "collision_background",
    }:
        raise ValueError(f"Invalid run outcome for {reference.id}")
    if (
        not steps
        or final["steps"] != len(steps)
        or raw["dt"] != reference.dt
        or abs(final["t"] - len(steps) * reference.dt) > 1e-8
    ):
        raise ValueError(f"Time base mismatch for {reference.id}")
    for i, step in enumerate(steps):
        if step["k"] != i or abs(step["t"] - i * reference.dt) > 1e-8:
            raise ValueError(f"Missing sample for {reference.id}")
    v = tuple(step["v"] for step in steps)
    gap, end, onset = (), (), None
    if reference.kind == "st":
        gap = tuple(step["gap"] for step in steps)
        end = final["v"], final["gap"]
        if reference.policy == "alpamayo" and reference.arm in {
            "layer",
            "uncapped",
            "observer",
            "realtime",
            "delay",
            "under",
            "over",
        }:
            with (path / "client_log.jsonl").open() as f:
                logs = (json.loads(line) for line in f if line.strip())
                onset = next((row["k"] for row in logs if row.get("gov", {}).get("onset")), None)
        elif reference.policy != "alpamayo" and reference.arm in {"layer", "distilled_layer"}:
            onset = next((s["k"] for s in steps if s.get("hit")), None)
    if not all(math.isfinite(x) and x >= 0 for x in (*v, *gap, *end)):
        raise ValueError(f"Invalid speed or clearance for {reference.id}")
    if onset is not None and not 0 <= onset < len(v):
        raise ValueError(f"Invalid first report for {reference.id}")
    return replace(reference, outcome=raw["outcome"], first_report=onset, speed=v, gap=gap, end=end)


def score(run):
    return events(run, transfer=run.suite.startswith("transfer_"))


def comparison(ref, fresh):
    equal = ref == fresh
    error = max(abs(x - y) for x, y in zip(ref.speed, fresh.speed))
    scored = score(fresh)
    return [
        ref.id,
        fresh.outcome,
        ref.outcome,
        len(fresh.speed),
        len(ref.speed),
        f"{error:.8g}",
        int(equal),
        int(scored == score(ref)),
        fresh.first_report,
        *[int(scored[k]) if k in scored else "" for k in ("stop", "fast", "lateral", "collision")],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="One or more run IDs")
    parser.add_argument("--all", action="store_true", help="Require a full set of 4058 outputs")
    parser.add_argument("--root", type=Path, default=OUT / "drives")
    parser.add_argument("--exact", action="store_true", help="Fail if any trace or outcome differs")
    args = parser.parse_args()
    if args.all == bool(args.ids):
        parser.error("Give run IDs or --all")
    references = {r.id: r for r in runs()}
    ids = list(references) if args.all else [s.zfill(4) for s in args.ids]
    if len(ids) != len(set(ids)) or set(ids) - set(references):
        parser.error("Unknown or duplicate run ID")
    if args.all and len(ids) != 4058:
        raise ValueError("Incomplete reference archive")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "outcome",
            "reference",
            "steps",
            "reference_steps",
            "max_speed_error_common",
            "identical",
            "same_events",
            "first_report",
            "stop",
            "fast",
            "lateral",
            "collision",
        ]
    )
    different = 0
    for rid in ids:
        ref = references[rid]
        new = load_record(ref, args.root / rid)
        writer.writerow(comparison(ref, new))
        different += new != ref
    if different and args.exact:
        raise SystemExit(f"{different} runs differ from the archived traces")


if __name__ == "__main__":
    main()
