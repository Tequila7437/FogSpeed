import io
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
CAMS = (
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_front_tele_30fov",
)
CAM_IDX = [0, 1, 2, 6]
AIR = np.array([0.81, 0.8, 0.83])


class Cam:
    def __init__(self, d, c, fogv):
        z = np.load(d / f"{c}.npz")
        self.jpg = z["jpg"]
        self.off = z["off"]
        self.arc = z["arc"]
        self.cache = {}
        self.fogv = fogv
        self.depth = np.load(d / f"{c}_depth.npz")["d"] if fogv else None
        if fogv and len(self.depth) != len(self.arc):
            raise SystemExit(f"{d}/{c} | depth frame count {len(self.depth)} differs from image count {len(self.arc)}")

    def get(self, s):
        i = int(np.argmin(np.abs(self.arc - s)))
        if i not in self.cache:
            if len(self.cache) > 300:
                self.cache.clear()
            im = np.asarray(
                Image.open(io.BytesIO(self.jpg[self.off[i] : self.off[i + 1]].tobytes())).convert("RGB")
            )
            if self.fogv:
                dm = np.asarray(
                    Image.fromarray(self.depth[i].astype(np.float32) / 100.0, mode="F").resize(
                        (im.shape[1], im.shape[0]), Image.BILINEAR
                    )
                )
                t = np.exp(-(3.912 / self.fogv) * dm)[..., None]
                im = (np.clip(im.astype(np.float64) / 255.0 * t + AIR * (1 - t), 0, 1) * 255).astype(
                    np.uint8
                )
            self.cache[i] = im
        return (self.cache[i], float(self.arc[i]))
