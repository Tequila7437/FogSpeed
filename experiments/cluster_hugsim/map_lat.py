import math
import numpy as np


def to_ego(P, pose):
    x, y, psi = pose
    d = np.asarray(P, float) - np.array([x, y])
    c, s = (math.cos(psi), math.sin(psi))
    fwd = d[:, 0] * c + d[:, 1] * s
    left = -d[:, 0] * s + d[:, 1] * c
    return np.stack([-left, fwd], 1)


def ref_lateral_at(ref_ego, y_q):
    R = np.asarray(ref_ego, float)
    m = R[:, 1] > -1.0
    R = R[m]
    if len(R) < 2:
        return np.full(len(y_q), np.nan)
    i0 = int(np.argmin(np.abs(R[:, 1])))
    if R[i0, 1] > 0 and i0 > 0:
        i0 -= 1
    R = R[i0:]
    keep = np.concatenate([[True], np.diff(R[:, 1]) > 0.001])
    R = R[keep]
    if len(R) < 2:
        return np.full(len(y_q), np.nan)
    y_q = np.asarray(y_q, float)
    out = np.interp(y_q, R[:, 1], R[:, 0])
    out[(y_q < R[0, 1]) | (y_q > R[-1, 1])] = np.nan
    return out


def blend_plan(plan, ref_world, pose_est, alpha):
    plan = np.asarray(plan, float).copy()
    if alpha <= 0 or ref_world is None:
        return (plan, 0)
    xr = ref_lateral_at(to_ego(ref_world, pose_est), plan[:, 1])
    ok = np.isfinite(xr)
    plan[ok, 0] = (1 - alpha) * plan[ok, 0] + alpha * xr[ok]
    return (plan, int(ok.sum()))


class LocNoise:
    def __init__(
        self, seed, dt=0.1, s_lat=0.1, s_yaw=math.radians(0.25), tau=2.0, p_out=0.13, t_out=3.0, on=True
    ):
        self.r = np.random.default_rng(seed)
        self.dt, self.on = (dt, on)
        self.a = math.exp(-dt / tau)
        self.s_lat, self.s_yaw = (s_lat, s_yaw)
        self.e_lat = self.r.normal(0, s_lat) if on else 0.0
        self.e_yaw = self.r.normal(0, s_yaw) if on else 0.0
        self.q_exit = dt / t_out
        self.q_enter = self.q_exit * p_out / max(1 - p_out, 1e-09)
        self.out = False

    def step(self, pose):
        if not self.on:
            return (tuple(pose), False)
        b = math.sqrt(1 - self.a**2)
        self.e_lat = self.a * self.e_lat + b * self.r.normal(0, self.s_lat)
        self.e_yaw = self.a * self.e_yaw + b * self.r.normal(0, self.s_yaw)
        self.out = self.r.random() >= self.q_exit if self.out else self.r.random() < self.q_enter
        x, y, psi = pose
        return (
            (x - self.e_lat * math.sin(psi), y + self.e_lat * math.cos(psi), psi + self.e_yaw),
            self.out,
        )
