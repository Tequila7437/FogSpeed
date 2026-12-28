import numpy as np

TAU = 0.5 * np.arange(1, 7)


def progress(plan):
    s = np.zeros(len(plan))
    prev = np.zeros(2)
    d_prev = np.array([0.0, 1.0])
    acc = 0.0
    for j, p in enumerate(plan):
        d = p - prev
        L = float(np.hypot(*d))
        if L > 1e-06 and float(d @ d_prev) >= 0:
            acc += L
            d_prev = d / L
        s[j] = acc
        prev = p
    return s


def cap_waypoints(out, v_cap):
    out = np.asarray(out, float)
    if v_cap is None or v_cap <= 0:
        return (out, False)
    s = progress(out)
    target = np.minimum(s, v_cap * TAU)
    if np.all(target >= s - 1e-09):
        return (out, False)
    pts = np.vstack([[0.0, 0.0], out])
    seg = np.concatenate([[0.0], s])
    keep = np.concatenate([[True], np.diff(seg) > 1e-09])
    seg_u, pts_u = (seg[keep], pts[keep])
    x = np.interp(target, seg_u, pts_u[:, 0])
    y = np.interp(target, seg_u, pts_u[:, 1])
    return (np.stack([x, y], 1), True)


def rand_history(seed, n_plan, p, key=0):
    return bool(np.random.default_rng([int(seed), int(n_plan), 20261201, int(key)]).random() < p)
