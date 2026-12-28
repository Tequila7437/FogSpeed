import os
import numpy as np

AIR = np.array([0.81, 0.8, 0.83])


def lin(E):
    return np.where(E <= 0.04045, E / 12.92, ((E + 0.055) / 1.055) ** 2.4)


def enc(L):
    return np.where(L <= 0.0031308, 12.92 * L, 1.055 * np.clip(L, 0, None) ** (1 / 2.4) - 0.055)


def config():
    v = os.environ.get("FOG_V", "").strip()
    return (
        float(v) if v and float(v) > 0 else None,
        os.environ.get("FOG_MODEL", "S").strip(),
        int(os.environ.get("FOG_SKY_ID", "10")),
    )


def fog_image(rgb, depth, semantic, V, model="S", sky_id=10):
    d = depth.astype(np.float64)
    d = np.where(~np.isfinite(d) | (d <= 0), 400.0, d)
    if semantic is not None:
        d = np.where(semantic == sky_id, 400.0, d)
    E = rgb.astype(np.float64) / 255.0
    t = np.exp(-(3.912 / V) * d)[..., None]
    if model == "S":
        F = E * t + AIR * (1 - t)
    else:
        LJ = lin(E)
        L = LJ * t + lin(AIR) * (1 - t)
        if model == "LE":
            L = L * (LJ.mean() / max(L.mean(), 1e-09))
        F = enc(L)
    return (np.clip(F, 0, 1) * 255).astype(np.uint8)


def apply(obs):
    V, model, sky_id = config()
    if V is None:
        return obs
    for cam in list(obs["rgb"].keys()):
        obs["rgb"][cam] = fog_image(
            obs["rgb"][cam], obs["depth"][cam], obs["semantic"].get(cam), V, model, sky_id
        )
    return obs
