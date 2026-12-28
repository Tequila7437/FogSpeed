import hashlib
import numpy as np
from scipy.stats import wilcoxon


def paired(diff):
    diff = np.asarray(diff, dtype=np.float64)
    seed = int.from_bytes(hashlib.blake2b(diff.tobytes(), digest_size=8).digest(), "big")
    rng = np.random.default_rng(seed)
    pw = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    flips = rng.choice([-1, 1], size=(50000, len(diff)))
    perm = (flips * diff).mean(1)
    pp = float((np.abs(perm) >= abs(diff.mean())).mean())
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return {
        "mean": float(diff.mean()),
        "median": float(np.median(diff)),
        "p_wilcoxon": pw,
        "p_perm": pp,
        "mde": float(2.8 * se),
        "n": int(len(diff)),
        "sig": bool(pw < 0.05 and pp < 0.05),
    }
