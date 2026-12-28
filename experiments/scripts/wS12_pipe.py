import json
from pathlib import Path
import cv2
import numpy as np
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
CAL = Path(str(_ROOT / "data/PixelAccurateBenchmark/data/calibration/calib_cam_stereo_left.json"))
W_IMG, H_IMG = (1920, 1024)


def fb(x, bitdepth=16):
    return int(x * 2**bitdepth)


KNEES = {
    "day": [
        [fb(0.005), fb(0.05)],
        [fb(0.01), fb(0.2)],
        [fb(0.03), fb(0.35)],
        [fb(0.05), fb(0.4)],
        [fb(0.1), fb(0.5)],
        [fb(0.2), fb(0.7)],
        [fb(0.3), fb(0.8)],
        [fb(0.4), fb(0.9)],
        [fb(0.5), fb(0.98)],
    ],
    "night": [
        [fb(0.0025), fb(0.1)],
        [fb(0.005), fb(0.25)],
        [fb(0.01), fb(0.4)],
        [fb(0.1), fb(0.8)],
        [fb(0.2), fb(0.9)],
        [fb(0.3), fb(0.98)],
    ],
}


def lut16(dn):
    pts = [[0, 0]] + KNEES[dn] + [[2**16, 2**16]]
    lut = np.zeros(2**16, np.float64)
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        m = (y2 - y1) / (x2 - x1)
        c = y1 - m * x1
        x = np.arange(x1, x2)
        lut[x1:x2] = np.floor(m * x + c)
    return np.clip(lut, 0, 65535).astype(np.uint16)


_LUT = {dn: lut16(dn) for dn in ("day", "night")}


def inv8(dn):
    code = (_LUT[dn] >> 8).astype(np.int64)
    x = np.arange(65536, dtype=np.float64)
    s = np.bincount(code, weights=x, minlength=256)
    n = np.bincount(code, minlength=256)
    v = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    ok = ~np.isnan(v)
    v = np.interp(np.arange(256), np.arange(256)[ok], v[ok])
    return v / 65536.0


_INV8 = {dn: inv8(dn) for dn in ("day", "night")}


def _calib():
    c = json.loads(CAL.read_text())
    K = np.array(c["K"]).reshape(3, 3)
    D = np.array(c["D"])
    R = np.array(c["R"]).reshape(3, 3)
    P = np.array(c["P"]).reshape(3, 4)
    return (K, D, R, P)


_K, _D, _R, _P = _calib()
_MX, _MY = cv2.initUndistortRectifyMap(_K, _D, _R, _P, (W_IMG, H_IMG), cv2.CV_32FC1)
RECT_VALID = (_MX >= 0) & (_MX <= W_IMG - 1) & (_MY >= 0) & (_MY <= H_IMG - 1)


def encode8(lin, dn):
    x16 = np.clip(np.rint(np.asarray(lin, np.float64) * 65536.0), 0, 65535).astype(np.int64)
    return (_LUT[dn][x16] >> 8).astype(np.uint8)


def decode8(pre8, dn):
    return _INV8[dn][pre8.astype(np.int64)]
