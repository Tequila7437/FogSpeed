"""Correct small steering errors while preserving deliberate turns and acceleration."""

import hashlib
from multiprocessing.connection import Client
from pathlib import Path
import os
import sys

import numpy as np

CLIENTS = Path(__file__).resolve().parent / "clients"
sys.path.insert(0, str(CLIENTS))
from ltf_client import CAMS, camera_feature, status_feature, waypoints
import ctrl_pp


def request(socket, camera, status):
    if camera.shape != (3, 256, 1024) or status.shape != (8,):
        raise ValueError("Unexpected visual or odometry inputs")
    if camera.dtype != np.float32 or status.dtype != np.float32:
        raise ValueError("Expected float32 inputs")
    with Client(socket, family="AF_UNIX") as conn:
        conn.send_bytes(camera.tobytes())
        conn.send_bytes(status.tobytes())
        if not conn.poll(90):
            raise TimeoutError("No steering plan")
        return np.frombuffer(conn.recv_bytes(96), np.float32).reshape(8, 3)


def exchange(socket, observation, sensor):
    camera = camera_feature(observation)
    status = status_feature(sensor)
    path = request(socket, camera, status)
    if not np.isfinite(path).all():
        raise ValueError("Nonfinite steering path")
    return path, hashlib.sha256(camera.tobytes()).hexdigest(), status


def native_weight(plan, heading=0.0):
    """Use planned lateral reach and the accumulated turn from wheel odometry."""
    x, y = plan[-1]
    length2 = x * x + y * y
    offset = 10.0 * abs(np.sin(heading))
    if y > 0.0 and length2 >= 1.0:
        reach = 100.0 * abs(x) / min(100.0, max(length2, 9.0))
        offset = max(offset, reach)
    return float(np.clip(offset / 0.85 - 1.0, 0.0, 1.0))


class PathControl:
    """Store a plan in a local frame reset on each inference, at 2 Hz."""

    def __init__(self, socket, infer=exchange):
        self.socket = socket
        self.infer = infer
        self.next_step = 0
        self.plan = None
        self.heading = 0.0

    def step(self, obs, info, log, native, acceleration):
        k = log["k"]
        t = float(info["timestamp"])
        v = float(info["ego_velo"])
        steer = float(info["ego_steer"])
        if k != self.next_step or abs(t - k * 0.1) > 1e-6:
            raise ValueError("Unexpected control time")
        if k:
            self.heading -= 0.1 * v * np.tan(steer) / 2.7
        if k % 5 == 0:
            # The visual model receives physical odometry, before any speed override.
            inputs = dict(ego_velo=v, ego_steer=steer, accelerate=float(info["accelerate"]))
            rgb = {key: obs["rgb"][key] for key in CAMS}
            path, digest, status = self.infer(self.socket, {"rgb": rgb}, inputs)
            if path.shape != (8, 3):
                raise ValueError("Expected eight waypoints")
            self.plan = dict(
                xy=np.vstack([np.zeros(2), path[:, :2]]),
                t=t + 0.5 * np.arange(9),
            )
            self.x = self.y = self.angle = 0.0
            log["steering_update"] = dict(camera=digest, status=status.tolist(), path=path.tolist())
        else:
            self.x += 0.1 * v * np.cos(self.angle)
            self.y += 0.1 * v * np.sin(self.angle)
            self.angle -= 0.1 * v * np.tan(steer) / 2.7
        path = waypoints(self.plan, (self.x, self.y, self.angle), t)
        _, rate = ctrl_pp.control(path, v, steer, 0.1)
        log["steering_native"] = float(native)
        log["acc_native"] = float(acceleration)
        self.next_step += 1
        return rate


def active():
    mode = os.environ.get("FOGSPEED_STEERING", "native")
    if mode == "native":
        return None
    if mode != "distilled":
        raise ValueError(mode)
    return PathControl(os.environ["FOGSPEED_STEERING_SOCKET"])


def control(helper, obs, info, log, plan, acc, rate):
    """The optional steering controller cannot change speed or the policy plan."""
    if helper is not None:
        correction = helper.step(obs, info, log, rate, acc)
        weight = native_weight(plan, helper.heading)
        log["heading_change"] = float(helper.heading)
        rate = weight * rate + (1.0 - weight) * correction
        log["native_weight"] = weight
        log["policy_plan"] = plan.tolist()
    return acc, rate
