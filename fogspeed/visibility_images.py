"""Measure visibility error in front views of the real-time approaches.

Each record contains the results of both transforms of the same image.
The linear transform uses no rendering label. The matched setting uses
encoded input in conventional fog and linear input in calibrated fog.
The release includes the per-frame estimates and pixel-equivalence groups.
The photographs themselves remain subject to the dataset terms.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import cohort, dense, early_estimate, road_profile, roads

FILE = cohort.RESULTS / "visibility_images.jsonl.gz"
MODES = ("linear", "matched")
FOGS = (*cohort.STOP, "LF10")
LABELS = ("policy", "street", "fog", "seed")
CAUSES = ("window_short", "edge", "flat", "deconv", "no_zero2")
SEED = 2026123012


def case(r):
    return tuple(r[k] for k in LABELS)


def frame_id(q):
    return (*case(q), q["frame"])


def inventory():
    raw = cohort.read()
    extra = dense.read()
    dense.check(extra, "LF10")
    cases = [
        q
        for m in cohort.POLICIES
        for g in ("realtime", "dense")
        for q in early_estimate.trials(g, raw, m, extra)
    ]
    if len(cases) != 400 or len(set(map(case, cases))) != len(cases):
        raise ValueError("Missing or repeated run")
    return sorted(cases, key=case)


def records(root):
    """Read files from POLICY/STREET/FOG/SEED/0000.jpg, 0010.jpg, etc."""
    from PIL import Image

    table, result = {}, []
    for r in inventory():
        folder = Path(root).joinpath(*case(r))
        for k in range(0, len(r["v"]), 10):
            with Image.open(folder / f"{k:04d}.jpg") as image:
                rgb = np.asarray(image.convert("RGB"))
            key = hashlib.sha256(rgb.tobytes()).digest()
            row = {f: r[f] for f in LABELS}
            row["frame"] = k
            row["group"] = table.setdefault(key, len(table))
            for name, flag in (("lin", True), ("enc", False)):
                row[name] = list(road_profile.estimate(rgb, linear=flag))
            result.append(row)
    return result


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(line) for line in stream]


def unique(rows):
    table = {}
    for row in rows:
        old = table.setdefault(row["group"], row)
        if any(old[k] != row[k] for k in ("street", "fog", "lin", "enc")):
            raise ValueError("Inconsistent labels or estimates for identical pixels")
    return list(table.values())


def validate(rows):
    keys = {(*case(r), k) for r in inventory() for k in range(0, len(r["v"]), 10)}
    if set(map(frame_id, rows)) != keys or len(rows) != len(keys):
        raise ValueError("Missing or duplicated frame")
    seen = set()
    for r in sorted(rows, key=frame_id):
        if set(r) != set(LABELS).union(("frame", "lin", "enc", "group")):
            raise ValueError("Unexpected image fields")
        j = r["group"]
        if type(j) is not int or not 0 <= j <= len(seen):
            raise ValueError("Unexpected equivalence class")
        seen.add(j)
        for mode in ("lin", "enc"):
            v, reason = r[mode]
            if v is None:
                if reason not in CAUSES:
                    raise ValueError("Unspecified missing estimate")
            elif not (math.isfinite(v) and v > 0 and reason == ""):
                raise ValueError("Invalid visibility")
    unique(rows)


def estimate(row, mode):
    if mode not in MODES or row["fog"] not in FOGS:
        raise ValueError("Unknown input transform or fog")
    encoded = mode == "matched" and row["fog"].startswith("S")
    return row["enc" if encoded else "lin"]


def outcome(row, mode):
    value, reason = estimate(row, mode)
    truth = int(row["fog"][-2:])
    if value is None:
        return "missing", None, reason
    label = "low" if value < 0.8 * truth else "high" if value > 1.2 * truth else "within"
    return label, 100.0 * (value / truth - 1.0), ""


def score(rows, mode, sample=False):
    if not rows:
        raise ValueError("No frames")
    outcomes = [outcome(r, mode) for r in rows]
    counts = Counter(t for t, _, _ in outcomes)
    signed = [s for _, s, _ in outcomes if s is not None]
    causes = Counter(w for _, _, w in outcomes if w)
    info = {k: counts[k] for k in ("low", "high", "within", "missing")}
    info.update(
        n=len(rows),
        valid=len(signed),
        causes=dict(causes),
        rate=100.0 * counts["within"] / len(rows),
        signed=float(np.median(signed)) if signed else None,
        absolute=float(np.median(np.abs(signed))) if signed else None,
    )
    if sample:
        units = roads.units(cohort.NUSCENES, "log")[0]
        data = np.array(
            [sum(o[0] == "within" for r, o in zip(rows, outcomes) if r["street"] in u) for u in units]
        )
        denom = np.array([sum(r["street"] in u for r in rows) for u in units])
        if (
            len(units) != 6
            or data.sum() != counts["within"]
            or denom.min() <= 0
            or denom.sum() != len(rows)
        ):
            raise ValueError("Missing road or recording group")
        mult = np.random.default_rng(SEED).multinomial(6, [1 / 6] * 6, 10000)
        fractions = 100.0 * (mult @ data) / (mult @ denom)
        info["ci"] = np.percentile(fractions, [2.5, 97.5]).tolist()
        info["omit"] = (100.0 * (counts["within"] - data) / (len(rows) - denom)).tolist()
    return info


def summaries(rows):
    result = {}
    for name, group in (("start", [q for q in rows if q["frame"] == 0]), ("all", rows)):
        for suffix, subset in (("", group), ("_unique", unique(group))):
            table = {}
            for mode in MODES:
                parts = {
                    "all": subset,
                    "main": [q for q in subset if q["fog"] != "LF10"],
                    "calibrated": [q for q in subset if q["fog"].startswith("LF")],
                }
                parts.update({f: [q for q in subset if q["fog"] == f] for f in FOGS})
                table[mode] = {k: score(v, mode, sample=True) for k, v in parts.items()}
            result[name + suffix] = table
        for m in cohort.POLICIES:
            cohort_rows = [q for q in group if q["policy"] == m]
            result[name + "_" + m] = {
                mode: {
                    k: score(v, mode)
                    for k, v in (
                        ("all", cohort_rows),
                        ("unique", unique(cohort_rows)),
                        ("main", [q for q in cohort_rows if q["fog"] != "LF10"]),
                        ("calibrated", [q for q in cohort_rows if q["fog"].startswith("LF")]),
                    )
                }
                for mode in MODES
            }
    return result


def report(rows, source=None):
    validate(rows)
    if source:
        raw = records(source)
        for x, y in zip(sorted(rows, key=frame_id), raw):
            for k in ("lin", "enc"):
                u, v = x[k][0], y[k][0]
                if (
                    x[k][1] != y[k][1]
                    or (u is None) != (v is None)
                    or (u is not None and abs(u - v) > 1.0e-7)
                ):
                    raise ValueError("Check the rendered image and camera settings")
            if frame_id(x) != frame_id(y) or x["group"] != y["group"]:
                raise ValueError("Image identity changed")
    return summaries(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Folder of reconstructed front views")
    print(json.dumps(report(read(), parser.parse_args().images), allow_nan=False, indent=2))
