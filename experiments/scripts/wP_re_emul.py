import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


class Frames:
    def __init__(self, d):
        self.d = Path(d)
        L = [json.loads(q) for q in open(self.d / "client_log.jsonl") if q.strip()]
        xy = np.array([[r["x"], r["y"]] for r in L])
        self.k = np.array([r["k"] for r in L])
        self.arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        self.cache = {}
        have = {int(p.stem[2:]) for p in (self.d / "frames").glob("f_*.npz")}
        m = np.array([int(k) in have for k in self.k])
        self.k = self.k[m]
        self.arc = self.arc[m]
        if len(self.k) < 50:
            raise SystemExit(f"{d} contains only {len(self.k)} recorded frames")

    def index(self, s):
        return int(np.argmin(np.abs(self.arc - s)))

    def get(self, s):
        i = self.index(s)
        k = int(self.k[i])
        if k not in self.cache:
            if len(self.cache) > 400:
                self.cache.clear()
            self.cache[k] = np.load(self.d / "frames" / f"f_{k:04d}.npz")["x"]
        return (self.cache[k], float(self.arc[i]))
