import hashlib
import io
import os
import re
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "clients"))
P_MODE = (("clear", 0.25), ("S", 0.375), ("L", 0.375))
V_LO, V_HI = (8.0, 60.0)
FLUCT = 2.0


def jpeg_rt(img):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).copy()


def driver_fluct_field():
    src = open(os.path.join(HERE, "cl_fog_p03.py"), encoding="utf-8").read()
    m = re.search(
        "\\n(    def fluct_field\\(shape, V, depth, semantic, seed\\):\\n(?:        .*\\n|\\n)+?)\\n    def ",
        src,
    )
    if not m:
        raise SystemExit("Cannot find fluct_field in the simulator driver")
    body = "\n".join((l[4:] for l in m.group(1).splitlines()))

    class _A:
        fluct = FLUCT

    ns = {"np": np, "a": _A(), "FL": {}}
    exec(body, ns)
    return (ns["fluct_field"], hashlib.sha256(m.group(1).encode()).hexdigest()[:16])


FLUCT_FIELD, FLUCT_SRC_SHA = driver_fluct_field()


def draw(seed, epoch, idx):
    rng = np.random.default_rng([seed, epoch, idx])
    u = rng.random()
    acc = 0.0
    mode = P_MODE[-1][0]
    for m, p in P_MODE:
        acc += p
        if u < acc:
            mode = m
            break
    V = float(np.exp(rng.uniform(np.log(V_LO), np.log(V_HI))))
    return (mode, V, int(rng.integers(0, 2**31 - 1)))
