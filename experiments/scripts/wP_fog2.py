import numpy as np
from PIL import Image

AIR = np.array([0.81, 0.8, 0.83])


def lin(E):
    return np.where(E <= 0.04045, E / 12.92, ((E + 0.055) / 1.055) ** 2.4)


def enc(L):
    return np.where(L <= 0.0031308, 12.92 * L, 1.055 * np.clip(L, 0, None) ** (1 / 2.4) - 0.055)


def fog(EJ, d, V, model):
    t = np.exp(-(3.912 / V) * d)[:, :, None]
    if model == "S":
        return (np.clip(EJ * t + AIR * (1 - t), 0, 1), 1.0)
    LJ = lin(EJ)
    L = LJ * t + lin(AIR) * (1 - t)
    g = 1.0
    if model == "LE":
        g = float(LJ.mean() / L.mean())
        L = L * g
    return (np.clip(enc(L), 0, 1), g)


def load(pd, n):
    EJ = np.asarray(Image.open(pd / "clear" / n).convert("RGB"), dtype=np.float64) / 255
    d = np.asarray(Image.open(pd / "depth_m" / n.replace(".jpg", ".png")), dtype=np.float64) / 100.0
    return (EJ, d)
