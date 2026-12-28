import numpy as np

TAU = 0.5 * np.arange(1, 7)


def progress(plan):
    import ctrl_pp

    return ctrl_pp.progress(plan)


def control(plan, v, steer, dt, a_max=3.0, rate_max=0.4, wheelbase=2.7, steer_max=0.5):
    plan = np.asarray(plan, float)
    s = progress(plan)
    w = 0.5 * TAU**2
    a = float((w * (s - v * TAU)).sum() / (w**2).sum())
    if (s[5] - s[4]) / 0.5 < 0.3 and v > 0:
        a = min(a, -v * v / (2 * max(s[5], 0.05)))
    a = float(np.clip(a, -a_max, a_max))
    if v + a * dt < 0:
        a = -v / dt
    if s[5] < 1.0:
        rate = 0.0
    else:
        d_la = float(np.clip(v * 1.0, 3.0, 20.0))
        d_la = min(d_la, s[5])
        pts = np.vstack([[0.0, 0.0], plan])
        seg = np.concatenate([[0.0], s])
        x_la = float(np.interp(d_la, seg, pts[:, 0]))
        y_la = float(np.interp(d_la, seg, pts[:, 1]))
        kappa = 2 * x_la / max(x_la * x_la + y_la * y_la, 1e-06)
        target = float(np.clip(np.arctan(wheelbase * kappa), -steer_max, steer_max))
        rate = float(np.clip((target - steer) / dt, -rate_max, rate_max))
    return (a, rate)
