import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p01_venv as PV

BETA = 1.9417


def a_env(V, v0=10.0, lo=1.0, hi=3.0):
    return min(hi, max(lo, (v0 - PV.v_env(V, 1.0, 0.49)) ** 2 / (2 * BETA * V)))


if __name__ == "__main__":
    print(f"{a_env(float(sys.argv[1])):.4f}")
