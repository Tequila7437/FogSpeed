"""Estimate visibility from the luminance inflection on the road ahead.

The relation between extinction and the inflection row follows Eq. (16) of
Hautière et al. (2006), doi:10.1007/s00138-005-0011-1. We use the center
of the image and a trimmed mean per row instead of region growing. All camera
parameters describe the 800 by 450 nuScenes front view rendered by HUGSIM.
"""

import math
import numpy as np

HORIZON = 234.99233131122904
HEIGHT = 1.4801653630391234 - 0.3
FOCAL = 225.0 / math.tan(math.radians(39.515728607991626) / 2.0)
RANGE_FACTOR = FOCAL * HEIGHT


def profile(rgb, linear=True):
    """Average the central half of the intensities in the middle 40% of each row."""
    if rgb.dtype != np.uint8 or rgb.shape != (450, 800, 3):
        raise ValueError("Expected a front camera RGB frame")
    x = rgb[:, 240:560, :].astype(np.float64) / 255.0
    if linear:
        x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return np.sort(x.mean(axis=2), axis=1)[:, 80:240].mean(axis=1)


def inflection(light, sigma):
    """Smooth a road profile and correct the shift of its inflection point."""
    radius = math.ceil(3.0 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    y = np.convolve(np.pad(light, radius, mode="edge"), kernel / kernel.sum(), mode="valid")
    low = math.ceil(HORIZON + 8.0)
    segment = y[low:]
    baseline = np.minimum.accumulate(segment)
    stop = np.flatnonzero(segment > baseline + max(0.015 * np.ptp(segment), 1.0e-6))
    high = low + int(stop[0]) if stop.size else len(y)
    if high - low < 24:
        return None, "window_short"
    gradient = (-y[4:] + 8.0 * y[3:-1] - 8.0 * y[1:-3] + y[:-4]) / 12.0
    d = np.gradient(y)
    d[2:-2] = gradient
    peak = low + int(np.argmin(d[low:high]))
    if peak in (low, high - 1):
        return None, "edge"
    if -d[peak] < 0.0002:
        return None, "flat"
    dd = np.gradient(np.gradient(y))
    dd[2:-2] = (-y[4:] + 16.0 * y[3:-1] - 30.0 * y[2:-2] + 16.0 * y[1:-3] - y[:-4]) / 12.0
    for j in range(max(low, peak - 40), min(high - 1, peak + 40)):
        if dd[j] < 0.0 <= dd[j + 1]:
            offset = j - dd[j] / (dd[j + 1] - dd[j]) - HORIZON
            det = offset**2 - 8.0 * sigma**2
            if det <= 0.0 or offset <= 0.0:
                return None, "deconv"
            row = HORIZON + (offset + math.sqrt(det)) * 0.5
            return row - HORIZON, ""
    return None, "no_zero2"


def estimate(rgb, linear=True):
    """Return the 2% visibility in meters, or a reason if the estimate is missing."""
    road = profile(rgb, linear)
    sigma = 5.0
    for _ in range(3):
        offset, reason = inflection(road, sigma)
        if offset is None:
            return None, reason
        sigma = min(15.0, max(3.0, 0.15 * offset))
    return 3.912 / (2.0 * offset / RANGE_FACTOR), ""
