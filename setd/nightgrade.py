"""Make night/dusk renders actually look like night.

Stable Diffusion paints bright daylight in any sketched window, whatever the prompt says. This module fixes that AFTER
rendering, with plain OpenCV/NumPy (no model, no GPU):

  1. find big, bright, colourless areas (window glare / sky)   -> a soft mask
  2. repaint them as a night sky (deep blue, keeping bars and curtains visible through the original brightness)
  3. gently darken and cool the rest of the picture, sparing small bright warm spots (lamps, candles)

Small or warm bright areas are kept on purpose, so a lamp stays a lamp. If no window is found, only the gentle
darkening is applied. Switch it off with the environment variable SETD_NO_GRADE=1.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image

# time -> (strength of the global darkening 0..1, night-sky colour at the top of a window, at the bottom)
_LOOK = {
    "night": (1.0, (0.020, 0.035, 0.100), (0.050, 0.080, 0.190)),
    "dusk": (0.5, (0.090, 0.130, 0.300), (0.330, 0.250, 0.330)),
}
MIN_AREA = 0.006      # a window/sky patch covers at least this share of the picture (lamps and candles are smaller)
MAX_SAT = 0.38        # lit lamps and candles are warm and saturated; window glare is nearly colourless


def window_mask(img: Image.Image) -> np.ndarray:
    """Soft float mask (H, W) in [0, 1]: 1 where a large bright colourless area (window / sky) is."""
    rgb = np.asarray(img.convert("RGB"), np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    val, sat = hsv[..., 2] / 255.0, hsv[..., 1] / 255.0
    thr = max(0.68, float(np.percentile(val, 92)) * 0.92)
    m = ((val > thr) & (sat < MAX_SAT)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # bridge window bars so a pane is one blob
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    area_min = MIN_AREA * m.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= area_min:
            keep[lab == i] = 1
    if not keep.any():
        return np.zeros(m.shape, np.float32)
    k = max(3, (min(m.shape) // 120) | 1)
    keep = cv2.dilate(keep, np.ones((k, k), np.uint8))
    return np.clip(cv2.GaussianBlur(keep.astype(np.float32), (0, 0), max(1.5, k / 2)), 0.0, 1.0)


def grade_time(img: Image.Image, time: str | None, strength: float = 1.0) -> Image.Image:
    """Return the picture graded for `time` ('night' or 'dusk'); other times come back unchanged."""
    if time not in _LOOK or os.environ.get("SETD_NO_GRADE") == "1" or strength <= 0:
        return img
    dark, top, bottom = _LOOK[time]
    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
    h, w = a.shape[:2]
    mask = window_mask(img)[..., None]

    # window / sky area: a vertical night-sky gradient, with the original brightness kept as detail (bars, curtains)
    grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    sky = np.array(top, np.float32) * (1 - grad) + np.array(bottom, np.float32) * grad
    lum = a.mean(axis=2, keepdims=True)
    sky = np.clip(sky * (0.6 + 0.9 * lum), 0.0, 1.0)

    # rest of the picture: darken mid-tones (highlights such as lamps survive a gamma curve) and cool it slightly
    s = float(np.clip(strength, 0.0, 1.0)) * dark
    rest = np.power(np.clip(a, 0, 1), 1.0 + 0.45 * s)
    rest = rest * (1.0 - 0.18 * s) * np.array([1.0 - 0.06 * s, 1.0 - 0.01 * s, 1.0 + 0.05 * s], np.float32)

    out = rest * (1.0 - mask * min(1.0, strength)) + sky * mask * min(1.0, strength)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
