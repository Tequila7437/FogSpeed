import numpy as np

CV2FLU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def rot_hall_from_cam(yaw, pitch, roll):
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def undistort_norm(u, v, p, iters=8):
    xd = (u - p["cx"]) / p["f"]
    yd = (v - p["cy"]) / p["f"]
    x, y = (xd.copy(), yd.copy())
    for _ in range(iters):
        r2 = x * x + y * y
        s = 1 + p["k1"] * r2 + p["k2"] * r2 * r2
        x, y = (xd / s, yd / s)
    return (x, y)


def project(P_hall, p):
    R = rot_hall_from_cam(p["yaw"], p["pitch"], p["roll"]) @ CV2FLU
    Pc = (P_hall - np.array([0.0, 0.0, p["h"]])) @ R
    Z = Pc[:, 2]
    x, y = (Pc[:, 0] / Z, Pc[:, 1] / Z)
    r2 = x * x + y * y
    s = 1 + p["k1"] * r2 + p["k2"] * r2 * r2
    return (np.stack([p["cx"] + p["f"] * x * s, p["cy"] + p["f"] * y * s], 1), Z)
