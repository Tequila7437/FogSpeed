import sys
from pathlib import Path
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
PAD = 200


def bp(x, lo, hi):
    a = x if lo == 0 else gaussian_filter(x, (lo, lo, 0))
    return a - gaussian_filter(x, (hi, hi, 0))


def crop(x, roi, shape):
    y0, y1, x0, x1 = roi
    ya, yb, xa, xb = (
        max(y0 - PAD, 0),
        min(y1 + PAD, shape[0]),
        max(x0 - PAD, 0),
        min(x1 + PAD, shape[1]),
    )
    return (x[ya:yb, xa:xb], (slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa)))
