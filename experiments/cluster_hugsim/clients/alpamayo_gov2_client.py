import numpy as np

CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
DT = 0.1
NH = 16
NF = 4


def history(poses, t, v_first):
    T = np.array([p[0] for p in poses])
    X = np.array([p[1] for p in poses])
    Y = np.array([p[2] for p in poses])
    Yw = np.unwrap(np.array([p[3] for p in poses]))
    tq = t + np.arange(-(NH - 1), 1) * DT
    xs, ys, yaws = (np.interp(tq, T, X), np.interp(tq, T, Y), np.interp(tq, T, Yw))
    pre = tq < T[0]
    if pre.any():
        dtb = tq[pre] - T[0]
        xs[pre] = X[0] + v_first * np.cos(Yw[0]) * dtb
        ys[pre] = Y[0] + v_first * np.sin(Yw[0]) * dtb
        yaws[pre] = Yw[0]
    x0, y0, yaw0 = (xs[-1], ys[-1], yaws[-1])
    c, s = (np.cos(yaw0), np.sin(yaw0))
    dx, dy = (xs - x0, ys - y0)
    xyz = np.stack([c * dx + s * dy, -s * dx + c * dy, np.zeros(NH)], 1)
    rel = yaws - yaw0
    R = np.zeros((NH, 3, 3))
    R[:, 0, 0] = np.cos(rel)
    R[:, 0, 1] = -np.sin(rel)
    R[:, 1, 0] = np.sin(rel)
    R[:, 1, 1] = np.cos(rel)
    R[:, 2, 2] = 1.0
    return (xyz, R)


def history_retimed(poses, v_cmd):
    X = np.array([p[1] for p in poses])
    Y = np.array([p[2] for p in poses])
    Yw = np.unwrap(np.array([p[3] for p in poses]))
    seg = np.hypot(np.diff(X), np.diff(Y))
    back = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    d = max(v_cmd, 0.0) * DT * np.arange(NH - 1, -1, -1)
    order = np.argsort(back)
    bs, xs_, ys_, yw_ = (back[order], X[order], Y[order], Yw[order])
    xs, ys, yaws = (np.interp(d, bs, xs_), np.interp(d, bs, ys_), np.interp(d, bs, yw_))
    far = d > bs[-1]
    if far.any():
        ext = d[far] - bs[-1]
        xs[far] = xs_[-1] - ext * np.cos(yw_[-1])
        ys[far] = ys_[-1] - ext * np.sin(yw_[-1])
        yaws[far] = yw_[-1]
    x0, y0, yaw0 = (X[-1], Y[-1], Yw[-1])
    c, s = (np.cos(yaw0), np.sin(yaw0))
    dx, dy = (xs - x0, ys - y0)
    xyz = np.stack([c * dx + s * dy, -s * dx + c * dy, np.zeros(NH)], 1)
    rel = yaws - yaw0
    R = np.zeros((NH, 3, 3))
    R[:, 0, 0] = np.cos(rel)
    R[:, 0, 1] = -np.sin(rel)
    R[:, 1, 0] = np.sin(rel)
    R[:, 1, 1] = np.cos(rel)
    R[:, 2, 2] = 1.0
    return (xyz, R)


def gov_update(st, t, score, venv, gate, see_thr, see_n, hold_s, a_brake, a_rec):
    st = dict(st)
    if score is not None:
        st["n_see"] = st["n_see"] + 1 if score > see_thr else 0
        if st["n_see"] >= see_n:
            st["t_seen"] = t
    brk = bool(
        gate
        and (st["n_see"] >= see_n or (st["t_seen"] is not None and t - st["t_seen"] < hold_s - 1e-09))
    )
    tgt = 0.0 if brk else venv
    dtc = max(t - st["t_cmd"], 0.0)
    v = st["v_cmd"]
    v = max(tgt, v - a_brake * dtc) if v > tgt else min(tgt, v + a_rec * dtc)
    onset = bool(brk and (not st["brk"]))
    st.update({"v_cmd": v, "t_cmd": t, "brk": brk})
    return (st, onset)


def waypoints(plan, pose, t):
    tq = t + 0.5 * np.arange(1, 7)
    xw = np.interp(tq, plan["t"], plan["xy"][:, 0])
    yw = np.interp(tq, plan["t"], plan["xy"][:, 1])
    c, s = (np.cos(pose[2]), np.sin(pose[2]))
    dx, dy = (xw - pose[0], yw - pose[1])
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    return np.stack([-left, fwd], 1)
