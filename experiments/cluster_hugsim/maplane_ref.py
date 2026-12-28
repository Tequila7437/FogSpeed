import json
import numpy as np


def load_ref(path):
    d = json.load(open(path))
    xy = np.asarray(d["xy"], float)
    br = d.get("breaks") or []
    return xy[: int(br[0]) + 1] if br else xy
