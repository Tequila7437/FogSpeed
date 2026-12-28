import sys
from pathlib import Path
import numpy as np

C = Path(__file__).resolve().parent.parent / "cluster_hugsim/clients"
sys.path.insert(0, str(C))
import alpamayo_srv5h as S
import alpamayo_gov2_client as G


def traj(v0, acc, w):
    P = []
    x = y = yaw = 0.0
    v = v0
    for i in range(31):
        P.append((0.1 * i, x, y, yaw))
        v = max(v + acc * 0.1, 0.0)
        yaw += w * 0.1
        x += v * np.cos(yaw) * 0.1
        y += v * np.sin(yaw) * 0.1
    return (P, v)


def four(P, v):
    t = P[-1][0]
    h0, R0 = S.history(P, t, 8.0)
    h1 = np.stack([max(v, 0.0) * S.DT * np.arange(-(S.NH - 1), 1), np.zeros(S.NH), np.zeros(S.NH)], 1)
    h2, R2 = S.history_retimed(P, v)
    h3, R3 = S.history_straight(h0)
    g2, gR = G.history_retimed(P, v)
    assert np.array_equal(h2, g2) and np.array_equal(R2, gR), "history_retimed differs from the gov2 reference"
    return (h0, h1, h2, h3)


ok = True
for nm, (P, v), rule in (
    ("(a) Straight, constant speed", traj(8.0, 0.0, 0.0), [(0, 1, 1e-09), (0, 2, 1e-06), (0, 3, 1e-09)]),
    ("(b) Straight, decelerating", traj(8.0, -4.0 / 3.0, 0.0), [(3, 0, 1e-09), (2, 1, 1e-06)]),
    ("(c) Right turn, constant speed", traj(6.0, 0.0, -0.2), [(2, 0, 0.002), (3, 1, 0.002)]),
):
    H = four(P, v)
    msg = []
    for i, j, tol in rule:
        d = float(np.abs(H[i] - H[j]).max())
        msg.append(f"|{i}−{j}| {d:.2e}")
        ok &= d <= tol
    d01 = float(np.abs(H[0] - H[1]).max())
    print(nm, f"final speed {v:.2f},", ",".join(msg), f"(reference |0−1| {d01:.2f})")
print("Self-test", "passed" if ok else "failed")
sys.exit(0 if ok else 1)
