"""Matched empty-street tests for frozen driving policies."""

import json
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .control import safe_speed

POLICIES = ("alpamayo", "uniad", "ltf", "drivor")
NUSCENES = tuple("scene-" + f"{i:04d}" for i in (51, 62, 71, 138, 166, 167, 254, 411, 418, 661))
FOG = ("S40", "S20", "S10", "LF40", "LF20")
LATERAL = ("off_route", "collision_background")


def clear_gate(run):
    """Evaluate all observations through 8 s. Retain earlier natural route completions."""
    assert run["fog"] == "clear"
    v = run["v"]
    end = len(v)
    if end <= 80 and run["outcome"] != "complete":
        return False
    return min(v[:81]) >= 0.5 and (end > 80 or run["final_speed"] >= 0.5)


def speed_events(run, second=False):
    """The optional second measurement window applies only to the transfer protocol."""
    v = run["v"]
    early, late = [], []
    t = 0.0
    for speed in v:
        if 4 <= t <= 8:
            early.append(speed)
        elif 8 < t <= 16:
            late.append(speed)
        t += 0.1
    limit = safe_speed(float(run["fog"].lstrip("SLF")))
    fast = bool(early and (fmean(early) > limit or (second and late and fmean(late) > limit)))
    stop = min(v) < 0.5 and run["street"] != "scene-0411"
    lateral = run["outcome"] in LATERAL
    return dict(
        assessed=bool(early),
        stop=stop,
        fast=fast,
        failure=stop or fast,
        lateral=lateral,
        clean=bool(early) and not (stop or fast or lateral),
    )


def summarize(rows):
    results = {}
    seen = set()
    groups = defaultdict(list)
    for r in rows:
        key = (r["policy"], r["stage"], r["street"], r["fog"], r["arm"])
        if key in seen:
            raise ValueError(f"Repeated case {key}")
        seen.add(key)
        groups[(r["policy"], r["stage"], r["arm"])].append(r)
    for (model, stage, arm), batch in sorted(groups.items()):
        info = {"n": len(batch)}
        if stage == "clear":
            for dataset, expected in (("nuScenes", 10), ("PandaSet", 11)):
                part = [r for r in batch if (r["street"] in NUSCENES) == (dataset == "nuScenes")]
                assert len(part) == expected
                info[dataset] = sum(map(clear_gate, part))
            info["eligible"] = info["nuScenes"] > 5 and info["PandaSet"] > 5
            info["lateral"] = sum(r["outcome"] in LATERAL for r in batch)
            info["stop"] = sum(min(r["v"]) < 0.5 for r in batch)
        else:
            assert stage in ("fog", "fix")
            assert len(batch) == (33 if stage == "fog" else 45)
            cnt = Counter()
            for r in batch:
                cnt.update(speed_events(r, second=stage == "fog"))
            info.update(dict(cnt))
        results.setdefault(model, {}).setdefault(stage, {})[arm] = info
    return results


def read(path=None):
    if path is None:
        path = Path(__file__).resolve().parents[1] / "results" / "benchmark.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


if __name__ == "__main__":
    print(json.dumps(summarize(read()), indent=2))
