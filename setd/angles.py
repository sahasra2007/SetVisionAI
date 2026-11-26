"""Cinematic viewpoints from ONE picture: the render is lifted into 3D with its depth map and seen from a moved camera.

Honest limits: nothing behind objects is known, so the gaps that open up are smeared in from their surroundings.
Keep moves small (a few degrees / a step to the side). For big viewpoint changes build the layout in "Plan a set"."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .walkable import disparity_to_distance, unproject

# name: (dx, dy, dz as a fraction of the scene's typical distance, yaw degrees, pitch degrees)
# camera looks down -Z; +x right, +y up; yaw > 0 turns left, pitch > 0 looks up.
VIEWS = {
    "Left 3/4": (-0.14, 0.0, 0.0, -9.0, 0.0),
    "Right 3/4": (0.14, 0.0, 0.0, 9.0, 0.0),
    "High angle": (0.0, 0.14, 0.0, 0.0, -9.0),
    "Low angle": (0.0, -0.10, 0.0, 0.0, 7.0),
    "Push in": (0.0, 0.0, -0.25, 0.0, 0.0),
    "Pull back": (0.0, 0.0, 0.20, 0.0, 0.0),
}


def _rot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return ry @ rx


def render_view(image: Image.Image, depth: np.ndarray, move=(0.0, 0.0, 0.0), yaw: float = 0.0, pitch: float = 0.0,
                fov: float = 65.0, near: float = 1.5, far: float = 10.0, max_side: int = 640) -> Image.Image:
    """Picture + depth (1 = near) -> the same scene from a camera moved by `move` (fractions of the median distance)."""
    img = image.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    rgb = np.array(img)
    h, w = rgb.shape[:2]
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    dist = disparity_to_distance(cv2.GaussianBlur(d, (0, 0), 1.0), near, far)
    us, vs = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    P = unproject(dist, w, h, fov, us, vs).reshape(-1, 3).astype(np.float64)
    t = np.array(move, np.float64) * float(np.median(dist))
    Q = (P - t) @ _rot(yaw, pitch)          # = R^T (P - t) for row vectors
    z = -Q[:, 2]
    f = (w / 2.0) / np.tan(np.radians(fov) / 2.0)
    ok = z > 0.05
    u = Q[:, 0] / np.maximum(z, 1e-6) * f + w / 2.0
    v = -Q[:, 1] / np.maximum(z, 1e-6) * f + h / 2.0
    col = rgb.reshape(-1, 3)
    out = np.zeros((h, w, 3), np.uint8)
    filled = np.zeros((h, w), bool)
    # two passes, far points first so near ones win: (1) a small footprint that closes cracks when the view stretches,
    # (2) the exact pixel on top, so an unmoved camera gives back the original picture
    ru, rv = np.floor(u + 0.5).astype(int), np.floor(v + 0.5).astype(int)

    def paint(U, V, Zs, C, valid):
        m = valid & (U >= 0) & (U < w) & (V >= 0) & (V < h)
        idx = np.argsort(-Zs[m])
        out[V[m][idx], U[m][idx]] = C[m][idx]
        filled[V[m][idx], U[m][idx]] = True

    paint(np.concatenate([ru + 1, ru, ru + 1]), np.concatenate([rv, rv + 1, rv + 1]), np.tile(z, 3), np.tile(col, (3, 1)), np.tile(ok, 3))
    paint(ru, rv, z, col, ok)
    holes = (~filled).astype(np.uint8) * 255
    holes = cv2.dilate(holes, np.ones((3, 3), np.uint8))
    if holes.any():
        out = cv2.inpaint(out, holes, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(out)


def standard_views(image: Image.Image, depth: np.ndarray, names: list[str] | None = None, **kw) -> list[tuple[Image.Image, str]]:
    """Contact sheet of cinematic viewpoints: [(image, caption)]. The original is first."""
    chosen = names or list(VIEWS)
    out = [(image.convert("RGB"), "Original")]
    for n in chosen:
        dx, dy, dz, yaw, pitch = VIEWS[n]
        out.append((render_view(image, depth, (dx, dy, dz), yaw, pitch, **kw), n))
    return out
