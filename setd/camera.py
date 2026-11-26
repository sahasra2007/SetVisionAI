"""Virtual cameras: projection, a small z-buffer rasteriser (clean hidden-line drawings and depth
maps from a Layout), shot planning, line-of-sight checks and camera paths."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry3d import Mesh, color_of
from .layout import Layout


@dataclass
class Camera:
    name: str = "cam"
    pos: tuple = (0.0, 0.0, 1.6)
    target: tuple = (0.0, 1.0, 1.2)
    lens_mm: float = 35.0
    sensor_w: float = 36.0  # full frame; Super35 is about 24.9
    up: tuple = (0.0, 0.0, 1.0)
    no_ceiling: bool = False  # drop the ceiling when rendering (top views)

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(**{k: (tuple(v) if k in ("pos", "target", "up") else v) for k, v in d.items()
                      if k in cls.__dataclass_fields__})

    def basis(self):
        pos = np.array(self.pos, float)
        f = np.array(self.target, float) - pos
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array(self.up, float))
        r /= np.linalg.norm(r)
        return pos, r, np.cross(r, f), f

    def focal_px(self, width: int) -> float:
        return width * self.lens_mm / self.sensor_w

    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.sensor_w / (2 * self.lens_mm)))


def project(points, cam: Camera, size=(768, 512)):
    """World points (N,3) -> pixel u, v and camera depth z."""
    pos, r, u, f = cam.basis()
    pc = (np.asarray(points, float) - pos) @ np.stack([r, u, f]).T
    fpx, (W, H) = cam.focal_px(size[0]), size
    z = pc[:, 2]
    safe = np.where(z > 1e-9, z, np.nan)
    return W / 2 + fpx * pc[:, 0] / safe, H / 2 - fpx * pc[:, 1] / safe, z


_LIGHT = np.array([-0.3, 0.5, -0.8]) / np.linalg.norm([-0.3, 0.5, -0.8])  # camera space


def _clip_near(P, near):
    out = []
    for i in range(3):
        a, b = P[i], P[(i + 1) % 3]
        ina, inb = a[2] >= near, b[2] >= near
        if ina:
            out.append(a)
        if ina != inb:
            out.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return out


def _raster_tri(S, Z, label, rgb_val, depth, lab, rgb):
    H, W = depth.shape
    x0, x1 = max(int(math.floor(S[:, 0].min())), 0), min(int(math.ceil(S[:, 0].max())), W - 1)
    y0, y1 = max(int(math.floor(S[:, 1].min())), 0), min(int(math.ceil(S[:, 1].max())), H - 1)
    if x1 < x0 or y1 < y0:
        return
    X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    (ax, ay), (bx, by), (cx, cy) = S
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(den) < 1e-9:
        return
    w0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
    w1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
    z = 1.0 / np.maximum(w0 / Z[0] + w1 / Z[1] + w2 / Z[2], 1e-9)
    sub_d, sub_l, sub_c = depth[y0:y1 + 1, x0:x1 + 1], lab[y0:y1 + 1, x0:x1 + 1], rgb[y0:y1 + 1, x0:x1 + 1]
    mask = inside & (z < sub_d)
    sub_d[mask] = z[mask]
    sub_l[mask] = label
    sub_c[mask] = rgb_val


class View:
    def __init__(self, depth, labels, rgb):
        self.depth, self.labels, self.rgb = depth, labels, rgb

    def lines(self, thickness: int = 2) -> np.ndarray:
        """White-on-black RGB line drawing (hidden lines removed): the sketch-style ControlNet input."""
        lab, e = self.labels, np.zeros(self.labels.shape, bool)
        e[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        e[:-1, :] |= lab[:-1, :] != lab[1:, :]
        e = cv2.dilate(e.astype(np.uint8) * 255, np.ones((thickness, thickness), np.uint8))
        return np.repeat(e[:, :, None], 3, axis=2)

    def depth_image(self) -> np.ndarray:
        """Near = bright, far = dark, background black (the convention of depth ControlNets)."""
        d, valid = self.depth, np.isfinite(self.depth)
        out = np.zeros(d.shape, np.float32)
        if valid.any():
            lo, hi = float(d[valid].min()), float(d[valid].max())
            out[valid] = 0.1 + 0.9 * (1 - (d[valid] - lo) / max(hi - lo, 1e-6))
        return np.repeat((out * 255).astype(np.uint8)[:, :, None], 3, axis=2)

    def shaded(self) -> np.ndarray:
        return (np.clip(self.rgb, 0, 1) * 255).astype(np.uint8)


def rasterize(meshes: list[Mesh], cam: Camera, size=(768, 512), near: float = 0.05) -> View:
    W, H = size
    pos, r, u, f = cam.basis()
    R, fpx = np.stack([r, u, f]), cam.focal_px(W)
    depth = np.full((H, W), np.inf, np.float32)
    lab = np.full((H, W), -1, np.int32)
    rgb = np.zeros((H, W, 3), np.float32)
    for m in meshes:
        pc = (m.verts - pos) @ R.T  # x right, y up, z forward
        col = np.array(color_of(m.material), np.float32)
        for tri, label in zip(m.faces, m.labels):
            P = pc[tri]
            n = np.cross(P[1] - P[0], P[2] - P[0])
            nl = np.linalg.norm(n)
            if nl < 1e-12:
                continue
            shade = 0.35 + 0.65 * abs(float(np.dot(n / nl, _LIGHT)))  # same for both triangles of a quad
            poly = _clip_near(P, near)
            for k in range(1, len(poly) - 1):
                T = np.array([poly[0], poly[k], poly[k + 1]])
                S = np.stack([W / 2 + fpx * T[:, 0] / T[:, 2], H / 2 - fpx * T[:, 1] / T[:, 2]], axis=1)
                _raster_tri(S, T[:, 2], int(label), col * shade, depth, lab, rgb)
    return View(depth, lab, rgb)


# ----------------------------------------------------------------- shot planning
def frame_distance(subject_height: float, lens_mm: float, fraction: float = 0.6, sensor_h: float = 24.0) -> float:
    """Distance at which a subject of `subject_height` fills `fraction` of the frame height."""
    return subject_height * lens_mm / (fraction * sensor_h)


def _inside_any(layout: Layout, x, y, z) -> bool:
    for o in layout.objects:
        x0, y0, z0, x1, y1, z1 = o.aabb()
        if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1:
            return True
    return False


def _place_around(layout, center, dist, z, inset=0.3):
    W, D = layout.width, layout.depth
    for shrink in (1.0, 0.85, 0.7, 0.55, 0.4):
        best, best_clear = None, -1.0
        for k in range(8):
            a = math.radians(45 * k)
            x, y = center[0] + dist * shrink * math.cos(a), center[1] + dist * shrink * math.sin(a)
            if not (inset <= x <= W - inset and inset <= y <= D - inset) or _inside_any(layout, x, y, z):
                continue
            clear = min(x, W - x, y, D - y)
            if clear > best_clear:
                best, best_clear = (x, y), clear
        if best:
            return best
    return (min(max(center[0], inset), W - inset), min(max(center[1], inset), D - inset))


def standard_shots(layout: Layout, subject: str | None = None, aspect: float = 1.5) -> list[Camera]:
    """Wide / medium / close / top shots. `subject` is an object name; default is the room centre."""
    W, D, H = layout.width, layout.depth, layout.height
    sensor_h = 36.0 / aspect
    obj = next((o for o in layout.objects if o.name == subject), None)
    center = (obj.x, obj.y) if obj else (W / 2, D / 2)
    tz = (obj.z + 0.6 * obj.h) if obj else 1.1
    sh = max(obj.h, 1.0) if obj else 1.5
    cams = [Camera("wide_sw", (0.4, 0.4, 1.5), (W / 2, D / 2, 1.1), 24),
            Camera("wide_ne", (W - 0.4, D - 0.4, 1.5), (W / 2, D / 2, 1.1), 24)]
    for name, lens, frac in (("medium", 35, 0.6), ("close", 85, 0.8)):
        x, y = _place_around(layout, center, frame_distance(sh, lens, frac, sensor_h), 1.5)
        cams.append(Camera(name, (x, y, 1.5), (center[0], center[1], tz), lens))
    top_h = 1.1 * max(W * 24 / 36, D * 24 / sensor_h)
    cams.append(Camera("top", (W / 2, D / 2, top_h), (W / 2, D / 2, 0.0), 24, up=(0, 1, 0), no_ceiling=True))
    return cams


def _seg_hits_aabb(p0, p1, box) -> bool:
    t0, t1, d = 0.0, 1.0, p1 - p0
    for i in range(3):
        lo, hi = box[i], box[i + 3]
        if abs(d[i]) < 1e-9:
            if p0[i] < lo or p0[i] > hi:
                return False
        else:
            a, b = (lo - p0[i]) / d[i], (hi - p0[i]) / d[i]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if t0 > t1:
                return False
    return True


def visibility(cam: Camera, layout: Layout, person) -> float:
    """Fraction of a person (head, chest, knees) with a clear line from the camera. Props only."""
    p0 = np.array(cam.pos, float)
    h = person.height
    samples = [np.array([person.x, person.y, z]) for z in (0.93 * h, 0.7 * h, 0.3 * h)]
    seen = 0
    for s in samples:
        blocked = False
        for o in layout.objects:
            x0, y0, z0, x1, y1, z1 = o.aabb()
            if x0 <= s[0] <= x1 and y0 <= s[1] <= y1 and z0 <= s[2] <= z1:
                continue  # person is overlapping this prop; ignore it
            if o.h > 0.3 and _seg_hits_aabb(p0, s, o.aabb()):
                blocked = True
                break
        seen += not blocked
    return seen / len(samples)


# ----------------------------------------------------------------- camera paths
def _catmull(p0, p1, p2, p3, t):
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def camera_path(waypoints: list[Camera], n: int) -> list[Camera]:
    """Smooth path through waypoint cameras (position, target and lens), n frames."""
    if len(waypoints) == 1:
        return [waypoints[0]] * n
    P, T = np.array([w.pos for w in waypoints], float), np.array([w.target for w in waypoints], float)
    Lm = np.array([w.lens_mm for w in waypoints], float)
    segs, last, out = len(P) - 1, len(P) - 1, []
    for i in range(n):
        s = i / max(n - 1, 1) * segs
        k = min(int(s), segs - 1)
        t = s - k
        idx = [max(k - 1, 0), k, k + 1, min(k + 2, last)]
        out.append(Camera(f"f{i:04d}", tuple(_catmull(*P[idx], t)), tuple(_catmull(*T[idx], t)),
                          float(Lm[k] + t * (Lm[k + 1] - Lm[k])), waypoints[0].sensor_w, waypoints[0].up))
    return out


def walkthrough_cameras(layout: Layout) -> list[Camera]:
    """Waypoints for a walk-through: the layout's own `walkthrough` list, else door -> middle -> room centre."""
    if layout.walkthrough:
        return [Camera.from_dict(c) for c in layout.walkthrough]
    door = next((o for o in layout.openings if o.kind == "door"), None)
    sx, sy = layout.opening_inside_point(door, 0.5) if door else (0.5, 0.5)
    cx, cy = layout.width / 2, layout.depth / 2
    return [Camera("start", (sx, sy, 1.6), (cx, cy, 1.2), 24),
            Camera("mid", ((sx + cx) / 2, (sy + cy) / 2 + 0.3, 1.6), (cx, cy + 0.5, 1.2), 28),
            Camera("end", (cx, cy - 0.3, 1.6), (layout.width * 0.8, layout.depth * 0.8, 1.2), 35)]


def orbit_cameras(layout: Layout, n: int, elevation_deg: float = 55.0, radius_factor: float = 0.85, lens_mm: float = 28.0) -> list[Camera]:
    """A 'dollhouse' orbit: the camera circles the room from outside and above (ceiling hidden), one full turn."""
    cx, cy = layout.width / 2, layout.depth / 2
    r = radius_factor * max(layout.width, layout.depth)
    h = r * math.tan(math.radians(elevation_deg)) + 0.5
    return [Camera(f"o{i:04d}", (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), h),
                   (cx, cy, 0.8), lens_mm, no_ceiling=True) for i in range(n)]
