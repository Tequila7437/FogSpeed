"""Driving renderer for a single RGB frame with metric depth.

Optional dependencies live in requirements/render.txt. The same sRGB transfer
functions and atmospheric light are used by the HUGSIM driver.
"""

import io
import math
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from experiments.cluster_hugsim.fog_hook import fog_image


@lru_cache(maxsize=12)
def normalization(height, width):
    scale = width / 1600
    rng = np.random.default_rng(2891)
    smooth = gaussian_filter(rng.standard_normal((height + 200, width + 200)), 3 * scale)
    band = gaussian_filter(smooth, 2 * scale) - gaussian_filter(smooth, 16 * scale)
    std = float(band[100:-100, 100:-100].std())
    if std <= 0:
        raise ValueError("Frame too small to calibrate noise")
    return std


def fluctuations(depth, semantic, visibility, seed):
    height, width = depth.shape
    scale = width / 1600
    distance = depth.astype(np.float64)
    distance = np.where(~np.isfinite(distance) | (distance <= 0), 400.0, distance)
    if semantic is not None:
        distance = np.where(semantic == 10, 400.0, distance)
    transmission = np.exp(-(3.912 / visibility) * distance)
    amp = 2.0 * np.sqrt(np.clip(1.0 - transmission**2, 0, 1))
    noise = np.random.default_rng(seed).standard_normal(depth.shape)
    return amp * gaussian_filter(noise, 3 * scale) / normalization(height, width)


def render(rgb, depth, visibility, *, calibrated=True, semantic=None, seed=0, camera=0, step=0, jpeg=75):
    """Use uint8 RGB, a matching H×W depth map in metres and visibility in metres.

    Class 10 is sky. Nonpositive or missing depths use the far plane (400 m).
    The noise key is (run seed, camera index, simulation step).
    """
    if not math.isfinite(visibility) or visibility <= 0:
        raise ValueError("Visibility must be finite and positive")
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected an H×W×3 RGB array with dtype uint8")
    if depth.shape != rgb.shape[:2] or (semantic is not None and semantic.shape != depth.shape):
        raise ValueError("RGB, depth and semantic arrays must be aligned")
    if not isinstance(jpeg, int) or not 0 <= jpeg <= 100:
        raise ValueError("Use JPEG quality 1–100, or 0 for no JPEG")
    image = fog_image(rgb, depth, semantic, visibility, model="L" if calibrated else "S")
    if jpeg:
        with io.BytesIO() as f:
            Image.fromarray(image).save(f, format="JPEG", quality=jpeg)
            f.seek(0)
            image = np.asarray(Image.open(f).convert("RGB")).copy()
    if calibrated:
        noise = fluctuations(depth, semantic, visibility, [seed, camera, step])
        image = np.clip(np.rint(image.astype(np.float64) + noise[..., None]), 0, 255).astype(np.uint8)
    return image
