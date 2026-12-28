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


def control(plan, v, steer, dt, a_max=3.0, rate_max=0.4, wheelbase=2.7, steer_max=0.5):
    plan = np.asarray(plan, float)
    s = progress(plan)
    w = 0.5 * TAU[:3] ** 2
    a = float((w * (s[:3] - v * TAU[:3])).sum() / (w**2).sum())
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


if __name__ == "__main__":

    def rollout(planner, v0, T, dt):
        x = y = th = steer = 0.0
        v = v0
        rows = []
        arc = 0.0
        L = 2.7
        for k in range(int(round(T / dt))):
            a, r = control(planner(k * dt, v, x, y, th), v, steer, dt)
            rows.append((k * dt, y, x, v, a, arc))
            v += a * dt
            steer += r * dt
            x += v * np.sin(th) * dt
            y += v * np.cos(th) * dt
            th += v * np.tan(steer) / L * dt
            arc += abs(v) * dt
        return np.array(rows)

    cruise = lambda vc, lat=0.0: lambda t, v, x, y, th: np.stack([lat * TAU, vc * TAU], 1)

    def decel(vc, tb, d):

        def f(t, v, x, y, th):
            if t < tb - 1e-09:
                return np.stack([np.zeros(6), vc * TAU], 1)
            ts = np.minimum(TAU, v / d) if v > 0 else np.zeros(6)
            return np.stack([np.zeros(6), v * ts - 0.5 * d * ts**2], 1)

        return f

    def stop_point(vc, tb, dist):
        st = {}

        def f(t, v, x, y, th):
            if t < tb - 1e-09:
                return np.stack([np.zeros(6), vc * TAU], 1)
            if "y" not in st:
                st["y"] = y + dist
            rem = st["y"] - y
            if rem <= 0:
                return np.stack([np.zeros(6), np.full(6, rem)], 1)
            d = max(v * v / (2 * rem), 0.001)
            ts = np.minimum(TAU, v / d) if v > 0 else np.zeros(6)
            return np.stack([np.zeros(6), np.minimum(v * ts - 0.5 * d * ts**2, rem)], 1)

        return f

    def lane_change(vc, off):

        def f(t, v, x, y, th):
            fw = vc * TAU
            lat_w = (off - x) * (1 - np.exp(-fw / 15.0))
            c, s_ = (np.cos(th), np.sin(th))
            return np.stack([c * lat_w - s_ * fw, s_ * lat_w + c * fw], 1)

        return f

    for dt in (0.25, 0.1):
        print(f"== dt {dt}")
        for v0 in (5.0, 10.0, 15.0):
            R = rollout(cruise(v0), v0, 6.0, dt)
            print(
                f"Straight cruise at {v0:g} | speed {R[:, 3].min():.2f} to {R[:, 3].max():.2f}, final lateral position {R[-1, 2]:+.3f}"
            )
            for d in (1.0, 2.0, 3.0, 6.0):
                R = rollout(decel(v0, 1.0, d), v0, 25.0, dt)
                i0 = int(round(1.0 / dt))
                stop = np.argmax(R[:, 3] <= 0.05) if (R[:, 3] <= 0.05).any() else len(R) - 1
                dist = R[stop, 5] - R[i0, 5]
                print(
                    f"  Planned deceleration {d:g} | stopping distance {dist:.1f} m (planned {v0**2 / (2 * d):.1f}), peak deceleration {-R[:, 4].min():.2f}, speed after stopping {R[stop:, 3].min():.3f} to {R[stop:, 3].max():.3f}"
                )
            for dist in (0.6 * v0**2 / 6, 1.5 * v0**2 / 6):
                R = rollout(stop_point(v0, 1.0, dist), v0, 20.0, dt)
                i0 = int(round(1.0 / dt))
                print(
                    f"  Stop target {dist:.1f} m ahead | displacement {R[-1, 1] - R[i0, 1]:.2f} m, final speed {R[-1, 3]:.3f}, peak speed over last 5 s {R[-int(5 / dt) :, 3].max():.3f}, lateral position {R[-1, 2]:+.3f}"
                )
        R = rollout(lane_change(10.0, 3.0), 10.0, 10.0, dt)
        print(
            f"Merge 3 m right at 10 m/s | lateral position at 10 s {R[-1, 2]:+.2f}, peak {R[:, 2].max():+.2f}, speed {R[-1, 3]:.2f}"
        )
