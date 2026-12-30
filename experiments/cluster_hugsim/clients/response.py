"""Longitudinal interventions and time stamps for frozen camera policies."""

from collections import deque

import numpy as np
from g8_law import G8Law
from p01_ops import TAU, cap_waypoints, progress

BASIC = {"orig", "fixed", "clamp", "cap", "capclamp", "dcp", "oracle", "e6"}
GOVERNED = {
    "g8",
    "observer",
    "uncapped",
    "no_observer",
    "combination",
    "no_ramp",
    "low",
    "high",
    "higher",
    "late1",
    "late2",
    "late3",
    "delay",
    "realtime",
    "tight",
}


def brake_along_plan(plan, speed, deceleration=3.0):
    """Apply the stopping trajectory to distances along the original polyline."""
    out = np.asarray(plan, float)
    s = progress(out)
    v = max(speed, 0.0)
    b = np.minimum(TAU, v / deceleration)
    bound = np.minimum(s, v * b - 0.5 * deceleration * b**2)
    points = np.vstack([[0.0, 0.0], out])
    segment = np.concatenate([[0.0], s])
    valid = np.concatenate([[True], np.diff(segment) > 1e-9])
    return np.stack([np.interp(bound, segment[valid], points[valid, j]) for j in (0, 1)], 1)


def profile(arm, visibility):
    if arm not in BASIC | GOVERNED:
        raise ValueError(arm)
    scale = {"low": 8, "high": 12, "higher": 14}.get(arm, 10)
    initial = {"late1": 10, "late2": 20, "late3": 30}.get(arm, 0)
    delay = 7 if arm in {"delay", "realtime", "tight"} else 0
    front = arm in {"realtime", "tight"}
    return dict(
        visibility=int(visibility * scale // 10),
        switch=initial,
        delay=delay,
        front=front,
        interval=5 if front else 1,
        observe=arm in GOVERNED and arm != "no_observer",
    )


class Response:
    """Apply speed inputs before planning and longitudinal limits after planning."""

    def __init__(self, arm, target, ramp, settings):
        self.arm = arm
        self.target = target
        self.settings = settings
        self.pending = deque()
        self.latest = None
        self.latest_step = None
        self.law = None
        self.output = None
        if arm in GOVERNED:
            combo = arm == "combination"
            self.law = G8Law(
                99.0 if arm == "observer" else target,
                10.0 if arm == "no_ramp" else 3.0 if combo or arm == "observer" else ramp,
                lead=0.0 if combo or arm == "observer" else 0.7,
                bias=0.0 if combo or arm == "observer" else 0.2,
            )

    def ask(self, k):
        s = self.settings
        return s["observe"] and k >= s["switch"] and k % s["interval"] == 0

    def before(self, row, info, result=None):
        k = row["k"]
        v = float(info["ego_velo"])
        if self.ask(k) != (result is not None):
            raise ValueError("Inconsistent observation time")
        if result is not None:
            self.pending.append((k + self.settings["delay"], k, result["q"]))
            row.update(
                asked=True,
                sample=result["q"],
                cache=result.get("cache", False),
                shape=result.get("shape"),
                fingerprint=result.get("fingerprint"),
            )
        while self.pending and self.pending[0][0] <= k:
            _, self.latest_step, self.latest = self.pending.popleft()
        if self.arm in ("fixed", "clamp", "capclamp"):
            read = 10.0 if self.arm == "fixed" else v
            row["v_read"] = read
            return dict(info, ego_velo=read, accelerate=0.0)
        if self.law is None or k < self.settings["switch"]:
            return info
        s0 = None if self.latest is None else self.latest[0][0]
        s2 = None if self.latest is None or self.latest[1] is None else self.latest[1][0]
        if self.arm == "observer" and self.law.st is not None:
            st = self.law.st
            if not (st["brk"] or st["latched"]):
                st["v_cmd"] = max(v, 0.0)
        o = self.law.step(row["t"], v, s0, s2)
        self.output = o
        row.update(o)
        row.update(vq=self.latest, source=self.latest_step, hit=s0 is not None and s0 > 0.0 and s2 <= 0.5)
        if self.arm == "observer":
            row["v_read"] = v
            return info
        return dict(info, ego_velo=o["v_read"], accelerate=0.0, clear_previous_bev=True)

    def after(self, row, plan):
        if self.arm in {"cap", "capclamp"}:
            row["cap_v"] = self.target
            result, clipped = cap_waypoints(plan, self.target)
            row["capped"] = bool(clipped)
            return result
        o = self.output
        if o is None:
            return plan
        if o["latched"]:
            row["held"] = True
            return np.zeros_like(plan)
        if self.arm not in {"observer", "uncapped"}:
            row["cap_v"] = o["v_cmd"]
            if o["v_cmd"] <= 1e-6:
                row["capped"] = True
                return np.zeros_like(plan)
            plan, clipped = cap_waypoints(plan, o["v_cmd"])
            row["capped"] = bool(clipped)
        if self.arm in {"observer", "tight"} and o["brk"]:
            row.update(direct=True, initial_wp=np.round(plan, 3).tolist())
            plan = brake_along_plan(plan, row["v"])
        return plan
