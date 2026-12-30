"""Sensitivity of first contact times to the followers' response.

Run python3 -m fogspeed.timing_response to replay each qualifying approach
up to the first report. The constant-speed check keeps the same drivers
and observation times on an empty road. No follower acts on advice yet.
"""

import json

import numpy as np

from . import capture, contact_curve, exposure, following_law

a = capture.a
MODES = ("baseline", "constant", "immediate", "continuous", "improved")


def first_contact(times, horizon):
    """Return the first contact tick for each platoon, or -1."""
    times = np.asarray(times, float)
    if times.ndim != 2 or not times.size or np.any(np.isinf(times)) or np.any(times <= 0):
        raise ValueError("Expected positive times or missing events")
    ticks = np.where(np.isnan(times), horizon + 1, times * 20)
    if np.any(np.isfinite(times) & (ticks > horizon + 1e-6)):
        raise ValueError("Contact after the last step")
    if np.max(np.abs(ticks - ticks.round())) > 1e-6:
        raise ValueError("Event outside the 20 Hz grid")
    earliest = ticks.min(axis=1).round().astype(int)
    return np.where(earliest > horizon, -1, earliest)


def prefix(row, constant):
    k = row["report"]
    end = capture.trigger(k, 7)
    if end is None or not k < len(row["v"]) or row["v"][0] != 10.0:
        raise ValueError("Missing report, speed history or starting speed")
    speed = np.array(row["v"][: k + 1], dtype=float)
    if not np.isfinite(speed).all() or np.any(speed < 0):
        raise ValueError("Invalid speed")
    if constant:
        speed[:] = 10.0
    plan = exposure.simulator().S.leader_track(np.arange(k + 1) * 0.1, speed, horizon=k * 0.1)
    if len(plan[0]) != end + 1:
        raise ValueError("Inconsistent trajectory length")
    return plan


def replay(row, mode):
    if mode not in MODES:
        raise ValueError(mode)
    vis = int(row["fog"][-2:])
    traj = prefix(row, mode == "constant")
    if mode == "improved":
        engine = following_law.engine()
        fp, law, x, u = following_law.initial("nuScenes", vis, "equilibrium")
    else:
        engine = exposure.simulator().D
        pop, law, pos, speed = exposure.start(vis)
        fp, x, u = exposure.alter(pop, law, pos, speed, "baseline" if mode == "constant" else mode)
    output = engine.simulate(traj, fp, idm=law, x_init=x, v_init=u, keep_traj=200)
    if engine.init_state_mismatch(output["init_aware"], x, traj, fp["rvis"], law["L"]):
        raise ValueError("Initial distance and visibility disagree")
    ticks = first_contact(output["t_crash"], len(traj[0]) - 1)
    path = [(s[1], s[2]) for s in output["traj"]]
    direct = contact_curve.timing.first_tick(path, traj[2], law["L"])
    if ticks.shape != (200,) or not np.array_equal(ticks, direct):
        raise ValueError("Bumper positions and contact log disagree")
    return ticks


def classify(ticks, report):
    image, end = (capture.trigger(report, n) for n in (0, 7))
    if image is None or np.any((ticks != -1) & ((ticks < 1) | (ticks > end))):
        raise ValueError("Event outside the observation interval")
    return (ticks > 0) & (ticks <= image), ticks > 0


def reference(row, events):
    ticks = np.full(200, -1)
    if row["report"] != events["report"] or any(row[k] != events[k] for k in a.ff.FIELDS):
        raise ValueError("Mismatched stop")
    end = capture.trigger(row["report"], 7)
    for i, relative, _ in events["report_time"]:
        if relative <= 0:
            if not 0 <= i < 200 or ticks[i] != -1 or relative <= -end:
                raise ValueError("Invalid first-contact record")
            ticks[i] = end + relative
    return ticks


def rows(data):
    events = contact_curve.read()
    original = [r for r in a.read() if r["batch"] == 0]
    contact_curve.analyze(events, original, a.co.POLICIES)
    lookup = a.ff.to_index(events)
    drives = a.ff.to_index([r for m in a.co.POLICIES for r in a.pt.runs(data, m)])
    if drives.keys() != lookup.keys():
        raise ValueError("Incomplete driving cohort")
    pairs = []
    for key, r in drives.items():
        if exposure.accepted(r) != ("start" in lookup[key]):
            raise ValueError("Stopping outcome differs from the timing experiment")
        if "start" in lookup[key]:
            pairs.append((r, reference(r, lookup[key])))
    return pairs


def score(pairs, mode):
    if not pairs:
        raise ValueError("Empty replay set")
    records = []
    for row, original in pairs:
        tick = replay(row, mode)
        if mode == "baseline" and not np.array_equal(tick, original):
            raise ValueError("First contact differs from the published curve")
        image, report = classify(tick, row["report"])
        shared = report & (original > 0)
        records.append(
            {
                "policy": row["policy"],
                "street": row["street"],
                "image": int(image.sum()),
                "report": int(report.sum()),
                "shared": int(shared.sum()),
            }
        )

    def tally(data):
        total = {k: sum(q[k] for q in data) for k in ("image", "report", "shared")}
        return dict(total, stops=len(data), replays=200 * len(data))

    return dict(
        all=tally(records),
        policy={m: tally([r for r in records if r["policy"] == m]) for m in a.co.POLICIES},
        street={k: tally([r for r in records if r["street"] == k]) for k in a.co.NUSCENES},
    )


if __name__ == "__main__":
    group = rows(a.co.read())
    for option in MODES:
        print(option, json.dumps(score(group, option), sort_keys=True))
