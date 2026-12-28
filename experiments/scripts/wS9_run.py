import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def mean_speed(tg, v, t0=4.0, t1=8.0):
    m = (tg >= t0 - 1e-09) & (tg <= t1 + 1e-09)
    return float(v[m].mean())
