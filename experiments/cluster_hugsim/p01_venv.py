import math
import sys

KAPPA_CON = 0.66
KAPPA_STD = 1.26
MOR_PER_V = 0.766


def v_max(R, t_lag, a=3.0):
    return a * (-t_lag + math.sqrt(t_lag**2 + 2.0 * max(R, 0.0) / a))


def v_env(V, scale=1.0, kappa=KAPPA_CON):
    return v_max(kappa * MOR_PER_V * V * scale - 1.5 - 0.5, 0.5 + 0.1)


def v_safe(V, kappa=KAPPA_CON):
    return v_max(kappa * MOR_PER_V * V - 1.5, 0.5)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(
            f"{v_env(float(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1.0, float(sys.argv[3]) if len(sys.argv) > 3 else KAPPA_CON):.4f}"
        )
    else:
        for V in (40, 20, 10):
            print(
                V,
                "v_env",
                round(v_env(V), 3),
                "v_safe κ_con",
                round(v_safe(V), 2),
                "κ_std",
                round(v_safe(V, KAPPA_STD), 2),
                "0.6 × MOR",
                round(v_env(V, 0.6), 3),
                "1.5 × MOR",
                round(v_env(V, 1.5), 3),
            )
