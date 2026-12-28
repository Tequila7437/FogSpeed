import numpy as np

NH = 16
DT = 0.1
W = 8.0 / 999


def center(k):
    return k * W - 4.0


def hist_bins(b):
    d = np.array([center(k) for k in b])
    x = np.concatenate([[0.0], np.cumsum(d)])
    x = x - x[-1]
    chk = [
        int(round((float(np.float32(x[i + 1]) - np.float32(x[i])) + 4.0) / 8.0 * 999)) for i in range(15)
    ]
    if chk != list(b):
        raise SystemExit(f"Single-precision level mismatch: {b} vs. {chk}")
    return (
        np.stack([x, np.zeros(NH), np.zeros(NH)], 1),
        np.tile(np.eye(3), (NH, 1, 1)),
        float(d[-1] / DT),
    )


def acc(traj, v, H=1.5):
    P = np.vstack([[0.0, 0.0], np.asarray(traj)])
    n = int(round(10 * H))
    s = float(np.linalg.norm(np.diff(P[: n + 1], axis=0), axis=1).sum())
    return 2 * (s - H * v) / (H * H)
