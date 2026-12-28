import json
import math
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HUG = ROOT / "outputs/w2/hugsim"
OUT = ROOT / "outputs/p09_prep"
MOR_PER_V = math.log(20.0) / math.log(50.0)
KAPPA_HUMAN = 1.14
KAPPA_HUMAN_SD = 0.2


def mor(V):
    return None if V is None else MOR_PER_V * V


T_PR_SSD, A_SSD = (2.5, 3.4)


def ssd_speed(D):
    k = 2 * A_SSD
    return (-k * T_PR_SSD + math.sqrt((k * T_PR_SSD) ** 2 + 4 * k * D)) / 2


def v_safe_human(V, v_clear=10.0, kappa=KAPPA_HUMAN):
    if V is None:
        return v_clear
    return min(ssd_speed(kappa * mor(V)), v_clear)


V_ENV_G3 = {20.0: 6.98, 10.0: 4.27}
V_CLEAR = 10.0
R_FOG, SR_FOG = (44.3 / 66.7, 9.39 / 66.7)
R_FOG_ALT, SR_FOG_ALT = (62.4 / 69.4, 7.3 / 69.4)
SR_CLEAR = 8.7 / 66.7
VTRC_BINS_FT = [(495 + 645) / 2, (360 + 495) / 2, (250 + 360) / 2, (155 + 250) / 2]
VTRC_BINS_MPH = [61.7, 60.7, 57.5, 51.2]
_fit = np.polyfit(np.log(np.asarray(VTRC_BINS_FT) * 0.3048), np.asarray(VTRC_BINS_MPH) / 66.7, 1)
SCALED_SLOPE, SCALED_ICPT = (float(_fit[0]), float(_fit[1]))
CV_FOG = 9.39 / 44.3


def r_scaled(V):
    return SCALED_ICPT + SCALED_SLOPE * math.log(mor(V))


Z_TRUNC = 2.5
TAU_LN_MU, TAU_LN_SIG = (0.17, 0.44)
G = 9.81
BMAX_G, BMAX_G_SD = (0.55, 0.07)
BMAX_ALT = 3.4
IDM = dict(T=1.6, a=0.73, b=1.67, delta=4.0, s0=2.0, L=5.0)
IDM_CITY = dict(T=1.0, a=1.0, b=1.5, delta=4.0, s0=2.0, L=5.0)
TTC_STAR, DRAC_STAR = (1.5, 3.4)
EQUIV_RATIO = (0.8, 1.25)
GATE40_CR, GATE40_EVENTS = (0.005, 20)
P96_SCENES = ["scene-0051", "scene-0062", "scene-0138", "scene-0661"]
N_FOLLOW = 10
K_PLATOON = 200
DT = 0.05
HORIZON = 120.0
POP_SEED = 20261124
BOOT_SEED = 909
N_BOOT = 10000
CAL_SCENES = ["scene-0166", "scene-0167", "scene-0254", "scene-0411", "scene-0418"]


def load_hug_run(path):
    r = json.load(open(path))
    L = r["log"]
    t = [e["t"] for e in L]
    v = [e["v"] for e in L]
    f = r.get("final") or {}
    if f and (not t or f["t"] > t[-1] + 1e-06):
        t.append(f["t"])
        v.append(f["v"])
    sc = r.get("scenario", {})
    return dict(
        t=np.asarray(t, float),
        v=np.asarray(v, float),
        outcome=r.get("outcome"),
        t_end=float(t[-1]),
        v_end=float(v[-1]),
        V=r.get("fog_v"),
        fog_model=r.get("fog_model"),
        v0=sc.get("start_velo"),
        max_time=r.get("max_time"),
        client=os.path.basename(str(r.get("client"))),
    )
