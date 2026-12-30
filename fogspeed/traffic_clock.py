"""Continue perception across the start of a recorded drive.

This implements the longitudinal update in wS9d_run.simulate while carrying
the time each vehicle came back into view. The driving log starts at t = 0.
The speed advice may take effect during the final seconds of initialization.
"""

from functools import lru_cache

import numpy as np

from .approach import start
from .advisory import desired
from .traffic import simulator


def evolve(track, law, params, x, v, clock=None, switch=None, target=None, score_from=0.0):
    """Follow a leader and return contact flags, conflict flags and the final state."""
    sim = simulator()
    times, u, y, present = track
    dt = sim.C.DT
    if not present.all() or not np.allclose(np.diff(times), dt):
        raise ValueError("A continuous leader is required")
    k, n = x.shape
    u = np.broadcast_to(u.reshape(len(times), -1), (len(times), k))
    y = np.broadcast_to(y.reshape(len(times), -1), (len(times), k))
    v0 = params["v0"]
    size = law["L"]
    if clock is None:
        previous = np.column_stack((y[0], x[:, :-1])) - size - x <= params["rvis"]
        entered = np.where(previous, -np.inf, np.inf)
    else:
        previous, entered = [a.copy() for a in clock]
    failed = np.zeros((k, n), bool)
    contact = np.zeros_like(failed)
    conflict = np.zeros_like(failed)
    leader_stop = np.full(k, np.inf)
    for i, t in enumerate(times[:-1]):
        if switch is not None and t >= switch:
            v0 = target
        front_x = np.minimum(y[i], leader_stop)
        front_v = np.where(np.isfinite(leader_stop), 0.0, u[i])
        gap = np.column_stack((front_x, x[:, :-1])) - size - x
        relative = v - np.column_stack((front_v, v[:, :-1]))
        visible = (gap <= params["rvis"]) & ~failed
        entered[visible & ~previous] = t
        previous = visible
        reacting = visible & (t - entered >= params["tau"])
        if t >= score_from:
            closing = (relative > 1e-9) & (gap > 0) & ~failed
            conflict |= closing & ((gap < 1.5 * relative) | (relative * relative > 6.8 * gap))
        free = sim.S.a_free(v, v0, law["a"], law["b"], law["delta"])
        idm = sim.S.a_idm(gap, v, relative, v0, law)
        accel = np.where(reacting, np.maximum(idm, -params["bmax"]), free)
        accel[failed] = 0.0
        updated = v + dt * accel
        step = 0.5 * (v + np.maximum(updated, 0)) * dt
        stop = updated < 0
        step[stop] = v[stop] ** 2 / (-2 * accel[stop])
        x = x + np.where(failed, 0.0, step)
        v = np.where(failed, 0.0, np.maximum(updated, 0.0))
        ahead = np.column_stack((np.minimum(y[i + 1], leader_stop), x[:, :-1]))
        hit = (ahead - size - x <= 0) & ~failed
        if hit.any():
            contact |= hit
            conflict |= hit
            failed |= hit
            failed[:, :-1] |= hit[:, 1:]
            v[failed] = 0.0
            x[hit] = ahead[hit] - size
            mask = hit[:, 0]
            leader_stop[mask] = y[i + 1, mask]
    return (x, v, (previous, entered)), conflict, contact


@lru_cache(None)
def prelude(visibility, advance):
    """Apply the advice in the last 0, 2 or 5 seconds of the original 100 seconds."""
    if advance not in (0, 2, 5):
        raise ValueError("Unknown lead time")
    sim = simulator()
    p, law, xx, vv = start(visibility)
    v0 = p["v0"]
    x = -np.cumsum(law["s0"] + v0 * law["T"] + law["L"], axis=1)
    cap = desired(p, sim.C.v_safe_human(visibility))["v0"]
    path = sim.D.warm_track(v0[:, 0])
    (position, speed, (seen, since)), risk, hit = evolve(
        path, law, p, x, v0, switch=100.0 - advance, target=cap, score_from=100.0 - advance
    )
    position = position - path[2][-1][:, None]
    if not advance and not (np.array_equal(position, xx) and np.array_equal(speed, vv)):
        raise ValueError("Did not reproduce the reference pre-roll")
    if hit.any():
        raise ValueError("A collision occurred during initialization")
    return position, speed, (seen, since - 100.0), risk


def replay(track, visibility, advance, reset=False):
    s = simulator()
    fp, law, _, _ = start(visibility)
    p = desired(fp, s.C.v_safe_human(visibility))
    x, v, timer, initial = prelude(visibility, advance)
    _, conflict, contact = evolve(track, law, p, x, v, None if reset else timer)
    return conflict | initial, contact
