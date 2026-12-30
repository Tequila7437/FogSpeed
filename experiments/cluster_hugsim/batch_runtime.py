"""Per-process scene storage and a local client connection for serial rollouts."""

from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import atexit
import copy
import gc
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile

import numpy as np


class Worker:
    def __init__(self):
        self.proc = None
        self.key = None
        self.ready = False

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.channel.sendall(b"null\n")
                self.proc.wait(timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc = None
            self.reader.close()
            self.channel.close()
            self.log.close()
            self.key = None

    def start(self, script, gpu, folder, model):
        key = (script, gpu, model)
        if key != self.key:
            self.close()
            self.channel, child = socket.socketpair()
            self.channel.settimeout(180)
            self.reader = self.channel.makefile("rb")
            env = dict(os.environ, FOGSPEED_CASE_FD=str(child.fileno()))
            self.log = (Path(os.environ["NAV_WORK"]) / (model + "_start.log")).open("a", buffering=1)
            with child:
                self.proc = subprocess.Popen(
                    ["bash", script, str(gpu), folder],
                    env=env,
                    pass_fds=(child.fileno(),),
                    stdout=self.log,
                    stderr=self.log,
                )
            self.key = key
        assert self.proc.poll() is None and not self.ready
        self.channel.sendall((json.dumps(str(folder)) + "\n").encode())
        self.ready = True
        return self.proc

    def finish(self):
        assert self.ready and self.reader.readline() == b"DONE\n"
        self.ready = False


def render_list(k, response, inputs):
    if k % 5 == 0:
        return tuple(inputs)
    if response.ask(k):
        return ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
    return ()


def isolate_tracks(render):
    """Keep planned actors local to the current HUGSIM camera and episode."""

    def fresh(viewpoint, prev_viewpoint=None, **kw):
        assert prev_viewpoint is None and not kw["unicycles"]
        planned = kw["planning"][0]
        assert set(planned) == set(kw["dynamic_gaussians"])
        # The simulator creates cameras without tracks. Its renderer adds them in place.
        viewpoint.dynamics = {}
        return render(viewpoint=viewpoint, prev_viewpoint=None, **kw)

    return fresh


class Environment:
    """Keep the scene geometry. Restore all mutable vehicle and planner state."""

    def __init__(self):
        self.env = self.version = None
        self.images = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.limit = 2400 * 1024 * 1024
        self.size = 0

    def acquire(self, make, version, ref, response, inputs, transform):
        self.hits = self.misses = 0
        if self.env is None or self.version != version:
            if self.env is not None:
                self.env.unwrapped._get_obs = self.native
                self.env.close()
                self.native = self.planner = self.steer = None
            self.env = None
            gc.collect()
            self.images.clear()
            self.size = 0
            self.env = make()
            self.version = version
            core = self.env.unwrapped
            core.render_fn = isolate_tracks(core.render_fn)
            self.native = core._get_obs
            self.planner = copy.deepcopy(core.planner)
            self.steer = copy.deepcopy(core.steer)
            self.initial = (core.last_accel, core.last_steer_rate)
            self.cameras = dict(core.cam_params)
            self.order = dict((c, i) for i, c in enumerate(sorted(core.cam_params)))
            core._get_obs = self.observe
        else:
            core = self.env.unwrapped
            core.steer = copy.deepcopy(self.steer)
            core.last_accel, core.last_steer_rate = self.initial
            core.planner = copy.deepcopy(self.planner)
        assert set(inputs) <= set(self.cameras) and "CAM_FRONT" in inputs
        self.ref = ref
        self.response = response
        self.inputs = inputs
        self.transform = transform
        return self.env

    def observe(self):
        core = self.env.unwrapped
        k = int(round(core.timestamp / core.dt))
        assert math.isclose(k * core.dt, core.timestamp, abs_tol=1e-6)
        requested = render_list(k, self.response, self.inputs)
        if not requested:
            return {"rgb": {}, "depth": {}, "semantic": {}}
        # Do not reuse images across a change in scene, time, moving objects or pose.
        world = (self.ref, k, core.ego.tobytes(), np.asarray(core.objs_list, np.float64).tobytes())
        key = (world, requested)
        if key in self.images:
            self.hits += 1
            self.images.move_to_end(key)
            return {"rgb": self.images[key].copy(), "depth": {}, "semantic": {}}
        self.misses += 1
        prev = core.cam_params
        try:
            core.cam_params = {name: p for name, p in prev.items() if name in requested}
            raw = self.native()
        finally:
            core.cam_params = prev
        assert set(raw["rgb"]) == set(requested)
        prepared = list(self.pool.map(lambda c: self.transform(raw, c, self.order[c], k), requested))
        rgb = dict(zip(requested, prepared))
        for value in rgb.values():
            value.flags.writeable = False
        self.images[key] = rgb.copy()
        self.size += sum(x.nbytes for x in prepared)
        while self.size > self.limit:
            _, values = self.images.popitem(last=False)
            self.size -= sum(x.nbytes for x in values.values())
        return {"rgb": rgb, "depth": {}, "semantic": {}}


worker = Worker()
reuse = Environment()
atexit.register(worker.close)
