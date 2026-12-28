import numpy as np

DT = 0.1
TAU = 0.5 * np.arange(1, 7)


def warm_wp(v, venv, a_env):
    vw = np.maximum(min(v, venv), v - a_env * DT * (np.arange(1, 65) - 0.5))
    cum = np.concatenate([[0.0], np.cumsum(np.maximum(vw, 0.0) * DT)])
    s = np.interp(TAU, DT * np.arange(65), cum)
    return np.stack([np.zeros(6), s], 1)


def lead_v(v, venv, a_env, lead):
    return max(venv, v - a_env * lead) if v > venv else max(v, 0.0)


def is_cruise(st, venv):
    return not st["brk"] and (not st["latched"]) and (st["v_cmd"] == venv)
