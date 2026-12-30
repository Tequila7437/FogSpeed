"""Compare the first image with assigning the missing-reading limit on every road.

Run python -m fogspeed.camera_control. The control never reads the image
and caps desired speed at the ten-driver value for 20 m visibility.
"""

import json
import numpy as np

from . import calibrated_advice as calibrated, camera_advice as ca, limits

ids = ca.images.case


def fixed():
    groups = {}
    for z in limits.read():
        if z["law"] != "standard":
            continue
        a = z.get("20")
        groups[ids(z)] = None if a is None else (a["strike"], float(np.mean(a["meters"])))
    if len(groups) != 320:
        raise ValueError("Unexpected number of real-time cases")
    for r in calibrated.read():
        entry = r.get("constant")
        q = None if entry is None else (entry["hit"], entry["meters"])
        if r["fog"] == "LF10":
            groups[ids(r)] = q
        else:
            prev = groups[ids(r)]
            if (q is None) != (prev is None) or (q and (q[0] != prev[0] or abs(q[1] - prev[1]) > 1.0e-8)):
                raise ValueError("Inconsistent control outcomes for a shared case")
    if len(groups) != 400:
        raise ValueError("Expected 400 approaches including calibrated 10 m")
    return groups


def report():
    rows = ca.read()
    constant = fixed()
    frames = {ids(q): q for q in ca.images.read() if q["frame"] == 0}
    if len(rows) != 400 or set(map(ids, rows)) != frames.keys() or frames.keys() != constant.keys():
        raise ValueError("Unmatched approaches")
    flags = np.zeros((400, 2, 200), bool)
    travel = np.zeros((400, 2))
    valid = np.zeros(400, bool)
    stop = np.zeros(400, bool)
    for i, r in enumerate(rows):
        ref = constant[ids(r)]
        valid[i] = frames[ids(r)]["lin"][0] is not None
        if ("linear" in r) != (ref is not None):
            raise ValueError("Mismatched test vehicle")
        if ref is not None:
            stop[i] = True
            flags[i, 0] = ~ca.a.decode(ref[0])
            flags[i, 1] = ~ca.a.decode(r["linear"][0])
            travel[i] = (ref[1], r["linear"][2])
    skip = stop & ~valid
    if not np.array_equal(flags[skip, 0], flags[skip, 1]) or not np.allclose(
        travel[skip, 0], travel[skip, 1], atol=1.0e-8, rtol=0
    ):
        raise ValueError("A missing reading should produce exactly the fixed control")
    result = {}
    for label, subset in ca.curve.sections(rows):
        z = flags[subset]
        out = ca.curve.paired(z[:, 1], z[:, 0])
        n = int(stop[subset].sum())
        out.update(
            pairs=len(z) * 200,
            stops=n,
            missing_stops=int(skip[subset].sum()),
            fixed=int(z[:, 0].sum()),
            image=int(z[:, 1].sum()),
            difference=(out["win"] - out["loss"]) / (2.0 * len(z)),
            meters=(travel[subset].sum(0) / n).tolist() if n else None,
        )
        if label in ("main", "calibrated"):
            sample, omit = ca.curve.resample([rows[i] for i in subset], z)
            out["ci"] = ca.curve.series(sample[:, 1] - sample[:, 0])
            out["omit"] = (omit[:, 1] - omit[:, 0]).tolist()
            out["control_ci"] = ca.curve.series(sample[:, 0])
        result[label] = out
    return result


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
