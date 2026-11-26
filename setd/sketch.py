"""Sketch utilities.

Convention everywhere: conditioning image = WHITE lines on BLACK background
(same as the public ControlNet canny models).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _gray(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)


def xdog_lines(gray, sigma=0.8, k=1.6, gamma=1.0, eps=-0.02, phi=50.0) -> np.ndarray:
    g = gray.astype(np.float32) / 255.0
    d = cv2.GaussianBlur(g, (0, 0), sigma) - gamma * cv2.GaussianBlur(g, (0, 0), sigma * k)
    out = np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps)))
    return ((out < 0.5) * 255).astype(np.uint8)


def canny_lines(gray, low=80, high=180) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), low, high)


def photo_to_lines(img: Image.Image, method: str = "mixed") -> np.ndarray:
    """Photo/render -> line map (uint8, lines=255)."""
    g = _gray(img)
    if method == "canny":
        return canny_lines(g)
    if method == "xdog":
        return xdog_lines(g)
    if method == "mixed":
        return cv2.bitwise_or(canny_lines(g), xdog_lines(g))
    raise ValueError(f"unknown method {method!r}")


def wobble(lines: np.ndarray, rng: np.random.Generator, alpha=5.0, sigma=20.0) -> np.ndarray:
    """Smooth random warp so lines look hand-drawn instead of pixel-perfect."""
    h, w = lines.shape
    dx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    dx, dy = dx / (dx.std() + 1e-6) * alpha, dy / (dy.std() + 1e-6) * alpha
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(lines, xs + dx, ys + dy, cv2.INTER_LINEAR)


def augment_sketch(lines: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Make synthetic sketches messier: wobble, variable thickness, gaps, noise."""
    out = wobble(lines, rng, alpha=float(rng.uniform(2, 7)))
    k = int(rng.integers(1, 4))
    out = cv2.dilate(out, np.ones((k, k), np.uint8))
    h, w = out.shape
    for _ in range(int(rng.integers(0, 12))):  # dropped strokes
        bw, bh = int(rng.integers(w // 30, w // 8)), int(rng.integers(h // 30, h // 8))
        x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
        out[y:y + bh, x:x + bw] = 0
    noise = (rng.random((h, w)) < 0.0002).astype(np.uint8) * 255
    return cv2.bitwise_or(out, noise)


def clean_hand_style(lines: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Clear, confident pen lines: slight wobble, steady thickness, no noise, no missing strokes."""
    out = wobble(lines, rng, alpha=float(rng.uniform(1.0, 2.0)), sigma=32.0)
    out = cv2.dilate(out, np.ones((2, 2), np.uint8))
    return (out > 80).astype(np.uint8) * 255


def clean_scan(g: np.ndarray, min_blob: int = 12) -> np.ndarray:
    """Gray scan/photo of a drawing (dark ink on light paper) -> binary ink map (255 = ink).

    Divides out uneven paper tone and shadows, keeps faint pencil strokes, drops paper-grain specks."""
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((15, 15), np.uint8)), (0, 0), 21)  # paper brightness, ignoring ink
    flat = np.clip(g.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 255.0, 0, 255).astype(np.uint8)
    ink = 255 - flat
    t, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = (ink > max(0.7 * t, 18)).astype(np.uint8) * 255  # 0.7: pencil is fainter than Otsu expects
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    small = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < min_blob])
    binary[small] = 0
    return binary


def prepare_conditioning(img: Image.Image, max_side: int = 768, multiple: int = 8) -> Image.Image:
    """User sketch (dark on light, scan or digital) -> white-on-black RGB, sized for the model.
    Scans of pencil/pen drawings are flattened first (uneven paper, faint strokes, grain)."""
    g = _gray(img)
    w, h = img.size
    s = max_side / max(w, h)
    nw = max(multiple, int(round(w * s / multiple)) * multiple)
    nh = max(multiple, int(round(h * s / multiple)) * multiple)
    g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    if g.mean() < 127:  # light lines on a dark background: flip so ink is always dark
        g = 255 - g
    binary = clean_scan(g)
    binary = cv2.dilate(binary, np.ones((2, 2), np.uint8))
    return Image.fromarray(binary).convert("RGB")
