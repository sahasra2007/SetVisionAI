"""Procedural 3D from a Layout: walls with door/window openings, floor, ceiling, props, people.
Meshes are triangle soups; every quad carries a face label so renders can draw clean edges."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .layout import WALLS, Layout

MATERIAL_COLORS = {  # linear-ish RGB 0..1, only for previews/export
    "plaster_paint": (0.86, 0.84, 0.78), "wallpaper": (0.78, 0.7, 0.6), "wood_paneling": (0.45, 0.3, 0.18),
    "brick_veneer": (0.6, 0.3, 0.22), "concrete": (0.55, 0.55, 0.55), "metal_panel": (0.65, 0.68, 0.72),
    "hardwood": (0.5, 0.35, 0.2), "carpet": (0.4, 0.35, 0.45), "tile": (0.75, 0.75, 0.72),
    "marble": (0.85, 0.85, 0.85), "concrete_floor": (0.5, 0.5, 0.5), "ceiling": (0.92, 0.92, 0.9),
    "wood": (0.55, 0.38, 0.22), "fabric": (0.5, 0.25, 0.25), "leather": (0.35, 0.2, 0.12),
    "metal": (0.6, 0.62, 0.65), "glass": (0.6, 0.8, 0.9), "door_wood": (0.4, 0.27, 0.16),
    "plant": (0.2, 0.5, 0.25), "person": (0.85, 0.6, 0.45), "trim": (0.93, 0.91, 0.86),
}


def color_of(material: str) -> tuple[float, float, float]:
    if material in MATERIAL_COLORS:
        return MATERIAL_COLORS[material]
    if isinstance(material, str) and material.startswith("rgb_") and len(material) == 10:  # colour taken from a picture
        try:
            return tuple(int(material[i:i + 2], 16) / 255.0 for i in (4, 6, 8))
        except ValueError:
            pass
    return (0.62, 0.62, 0.62)


@dataclass
class Mesh:
    name: str
    material: str
    verts: np.ndarray   # (N,3) float, z-up metres
    faces: np.ndarray   # (M,3) int triangles
    labels: np.ndarray  # (M,) int, one label per original quad


_QUADS = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def box(name, material, cx, cy, w, d, z0, h, rot, labels) -> Mesh:
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    base = [(cx + lx * c - ly * s, cy + lx * s + ly * c)
            for lx, ly in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]
    verts = [(x, y, z0) for x, y in base] + [(x, y, z0 + h) for x, y in base]
    faces, labs = [], []
    for a, b, c_, d_ in _QUADS:
        lab = next(labels)
        faces += [(a, b, c_), (a, c_, d_)]
        labs += [lab, lab]
    return Mesh(name, material, np.array(verts, float), np.array(faces, np.int32), np.array(labs, np.int32))


def wall_segments(length, height, openings):
    """Solid pieces (s0, s1, z0, z1) of one wall; openings = [(offset, width, sill, top)]."""
    out, cur = [], 0.0
    for off, w, sill, top in sorted(openings):
        off, end = max(off, 0.0), min(off + w, length)
        if off > cur + 1e-6:
            out.append((cur, off, 0.0, height))
        if sill > 1e-6:
            out.append((off, end, 0.0, sill))
        if top < height - 1e-6:
            out.append((off, end, top, height))
        cur = max(cur, end)
    if length > cur + 1e-6:
        out.append((cur, length, 0.0, height))
    return out


def _wall_box(layout: Layout, wall, s0, s1, z0, z1, thick, name, material, labels) -> Mesh:
    W, D, t = layout.width, layout.depth, thick
    mid, ln = (s0 + s1) / 2, s1 - s0
    cx, cy, w, d = {"south": (mid, -t / 2, ln, t), "north": (mid, D + t / 2, ln, t),
                    "west": (-t / 2, mid, t, ln), "east": (W + t / 2, mid, t, ln)}[wall]
    return box(name, material, cx, cy, w, d, z0, z1 - z0, 0, labels)


def object_parts(o):
    """A prop as several boxes (name, material|None, lx, ly, w, d, z0, h): chairs get legs and a back, shelves get
    boards, and so on, so sketches show real structure. lx/ly are offsets from the prop's centre in its own frame;
    local -y is its BACK, local +y its front. Everything stays inside the prop's w x d x h box."""
    w, d, h, z, k = o.w, o.d, o.h, o.z, o.kind
    t = 0.05
    P = []
    if k == "chair":
        sh = 0.5 * h
        for sx in (-1, 1):
            for sy in (-1, 1):
                P.append(("leg", None, sx * (w / 2 - 0.03), sy * (d / 2 - 0.03), 0.05, 0.05, z, sh))
        P += [("seat", None, 0, 0, w, d, z + sh, 0.06), ("back", None, 0, -d / 2 + 0.025, w, 0.05, z + sh + 0.06, h - sh - 0.06)]
    elif k in ("table", "sidetable", "console"):
        P.append(("top", None, 0, 0, w, d, z + h - t, t))
        for sx in (-1, 1):
            for sy in (-1, 1):
                P.append(("leg", None, sx * (w / 2 - 0.04), sy * (d / 2 - 0.04), 0.06, 0.06, z, h - t))
    elif k == "desk":
        P += [("top", None, 0, 0, w, d, z + h - t, t), ("side_l", None, -w / 2 + 0.03, 0, 0.05, d, z, h - t),
              ("side_r", None, w / 2 - 0.03, 0, 0.05, d, z, h - t), ("drawers", None, w / 2 - 0.25, 0, 0.4, d * 0.9, z + 0.1, h * 0.55)]
    elif k in ("sofa", "armchair"):
        arm = 0.14 if k == "sofa" else 0.12
        P += [("base", None, 0, 0, w, d, z, 0.45 * h), ("back", None, 0, -d / 2 + 0.11, w, 0.22, z + 0.45 * h, 0.55 * h),
              ("arm_l", None, -w / 2 + arm / 2, 0.05, arm, d - 0.1, z + 0.45 * h, 0.2 * h),
              ("arm_r", None, w / 2 - arm / 2, 0.05, arm, d - 0.1, z + 0.45 * h, 0.2 * h)]
        n = 2 if k == "sofa" else 1
        cw = (w - 2 * arm - 0.04) / n
        for i in range(n):
            P.append(("cushion", "fabric", -((n - 1) * cw / 2) + i * cw, 0.12, cw - 0.02, d - 0.3, z + 0.45 * h, 0.12 * h))
    elif k == "bed":
        P += [("frame", None, 0, 0, w, d, z, 0.45 * h), ("mattress", "fabric", 0, 0.03, w * 0.95, d * 0.93, z + 0.45 * h, 0.55 * h),
              ("headboard", None, 0, -d / 2 + 0.03, w, 0.06, z, h * 1.6)]
        for sx in (-1, 1):
            P.append(("pillow", "plaster_paint", sx * w * 0.22, -d / 2 + 0.32, w * 0.36, 0.3, z + h, 0.1))
    elif k == "shelf":
        P += [("back", None, 0, -d / 2 + 0.01, w, 0.02, z, h), ("side_l", None, -w / 2 + 0.015, 0, 0.03, d, z, h),
              ("side_r", None, w / 2 - 0.015, 0, 0.03, d, z, h)]
        for i in range(5):
            P.append(("board", None, 0, 0, w, d, z + i * (h - 0.03) / 4, 0.03))
    elif k == "cabinet":
        P += [("body", None, 0, 0, w, d, z, h), ("door_l", "wood", -w / 4, d / 2 + 0.01, w / 2 - 0.05, 0.02, z + 0.08, h - 0.16),
              ("door_r", "wood", w / 4, d / 2 + 0.01, w / 2 - 0.05, 0.02, z + 0.08, h - 0.16)]
    elif k == "lamp":
        if h > 1.2:
            P += [("foot", "metal", 0, 0, w * 0.5, d * 0.5, z, 0.03), ("pole", "metal", 0, 0, 0.04, 0.04, z, h * 0.78),
                  ("shade", "fabric", 0, 0, w, d, z + h * 0.75, h * 0.25)]
        else:
            P += [("base", "metal", 0, 0, w * 0.5, d * 0.5, z, h * 0.4), ("shade", "fabric", 0, 0, w, d, z + h * 0.45, h * 0.55)]
    elif k == "pendant":
        P += [("cord", "metal", 0, 0, 0.02, 0.02, z + h * 0.45, h * 0.55 + 0.4), ("shade", "fabric", 0, 0, w, d, z, h * 0.45)]
    elif k == "plant":
        P += [("pot", "tile", 0, 0, w * 0.7, d * 0.7, z, h * 0.3), ("leaves", "plant", 0, 0, w, d, z + h * 0.3, h * 0.7)]
    elif k in ("picture", "picture2", "mirror", "clock") and h < 1.5:
        P += [("frame", None, 0, 0, w, d, z, h),
              ("art", "glass" if k == "mirror" else "plaster_paint", 0, d / 2 * 0.5, w - 0.12, d, z + 0.06, h - 0.12)]
    elif k == "clock":  # tall clock
        P += [("body", None, 0, 0, w, d, z, h), ("face", "plaster_paint", 0, d / 2 + 0.01, w * 0.6, 0.02, z + h * 0.72, w * 0.6)]
    elif k == "bench":
        P += [("seat", None, 0, 0, w, d, z + h - 0.06, 0.06), ("leg_l", None, -w / 2 + 0.06, 0, 0.1, d, z, h - 0.06),
              ("leg_r", None, w / 2 - 0.06, 0, 0.1, d, z, h - 0.06)]
    elif k == "crate":
        P += [("body", None, 0, 0, w, d, z, h), ("slat1", "wood", 0, 0, w + 0.02, d + 0.02, z + h * 0.3, 0.04),
              ("slat2", "wood", 0, 0, w + 0.02, d + 0.02, z + h * 0.65, 0.04)]
    elif k == "stove":
        P += [("body", None, 0, 0, w, d, z, h * 0.85), ("pipe", "metal", 0, -d / 4, 0.12, 0.12, z + h * 0.85, h * 0.15),
              ("door", "metal", 0, d / 2 + 0.01, w * 0.5, 0.02, z + h * 0.2, h * 0.4)]
    elif k == "coat_rack":
        P += [("foot", None, 0, 0, w, d, z, 0.04), ("pole", None, 0, 0, 0.05, 0.05, z, h), ("hooks", None, 0, 0, w * 0.7, 0.04, z + h - 0.15, 0.04)]
    elif k == "books":
        P += [("book1", "fabric", 0, 0, w, d, z, h * 0.4), ("book2", "wood", 0.01, 0.01, w * 0.9, d * 0.9, z + h * 0.4, h * 0.35),
              ("book3", "leather", -0.01, 0, w * 0.8, d * 0.85, z + h * 0.75, h * 0.25)]
    elif k == "vase":
        P += [("body", None, 0, 0, w, d, z, h * 0.65), ("neck", None, 0, 0, w * 0.45, d * 0.45, z + h * 0.65, h * 0.35)]
    elif k == "bin":
        P += [("body", None, 0, 0, w * 0.9, d * 0.9, z, h * 0.85), ("rim", None, 0, 0, w, d, z + h * 0.85, h * 0.15)]
    else:
        P.append(("body", None, 0, 0, w, d, z, h))
    return P


def _plane_box(layout: Layout, wall, s0, s1, z0, z1, y0, y1, name, material, labels) -> Mesh:
    """Box on a wall: s0..s1 along the wall, y0..y1 = distance from the wall plane (positive = into the room)."""
    W, D = layout.width, layout.depth
    mid, ln, th, c = (s0 + s1) / 2, s1 - s0, y1 - y0, (y0 + y1) / 2
    cx, cy, w, d = {"south": (mid, c, ln, th), "north": (mid, D - c, ln, th),
                    "west": (c, mid, th, ln), "east": (W - c, mid, th, ln)}[wall]
    return box(name, material, cx, cy, w, d, z0, z1 - z0, 0, labels)


def _wall_details(layout: Layout, labels) -> list[Mesh]:
    out, H = [], layout.height
    for wall in WALLS:
        L = layout.wall_length(wall)
        doors = [(o.offset, o.width, 0.0, o.sill + o.height) for o in layout.openings if o.wall == wall and o.kind == "door"]
        for i, (s0, s1, z0, z1) in enumerate(wall_segments(L, 0.12, doors)):
            out.append(_plane_box(layout, wall, s0, s1, 0.0, 0.12, 0.0, 0.025, f"baseboard_{wall}_{i}", "trim", labels))
        for j, o in enumerate([o for o in layout.openings if o.wall == wall]):
            a, b, lo, hi, m = o.offset, o.offset + o.width, o.sill, min(o.sill + o.height, H), o.offset + o.width / 2
            bar = 0.06
            if o.kind == "window":
                parts = [(a, b, lo, lo + bar), (a, b, hi - bar, hi), (a, a + bar, lo, hi), (b - bar, b, lo, hi),
                         (m - 0.015, m + 0.015, lo, hi), (a, b, (lo + hi) / 2 - 0.015, (lo + hi) / 2 + 0.015)]
            else:
                parts = [(a - 0.07, a, 0.0, hi + 0.07), (b, b + 0.07, 0.0, hi + 0.07), (a - 0.07, b + 0.07, hi, hi + 0.07)]
            for k, (s0, s1, z0, z1) in enumerate(parts):
                out.append(_plane_box(layout, wall, s0, s1, z0, z1, 0.0, 0.07, f"{o.kind}_frame_{wall}{j}_{k}", "trim", labels))
            if o.kind == "door":  # raised panels and a handle on the door leaf
                pw = o.width - 0.3
                for k, (z0, z1) in enumerate(((0.25, 0.95), (1.15, hi - 0.2))):
                    out.append(_plane_box(layout, wall, m - pw / 2, m + pw / 2, z0, z1, -0.04, -0.015, f"door_panel_{wall}{j}_{k}", "door_wood", labels))
                out.append(_plane_box(layout, wall, b - 0.14, b - 0.1, 0.95, 1.1, -0.04, 0.03, f"door_handle_{wall}{j}", "metal", labels))
    return out


def build_meshes(layout: Layout, ceiling: bool = True, people: bool = True) -> list[Mesh]:
    labels = itertools.count()
    W, D, H, t = layout.width, layout.depth, layout.height, layout.wall_thickness
    meshes = [box("floor", layout.floor_material, W / 2, D / 2, W, D, -0.05, 0.05, 0, labels)]
    if ceiling:
        meshes.append(box("ceiling", "ceiling", W / 2, D / 2, W, D, H, 0.05, 0, labels))
    for wall in WALLS:
        ops = [o for o in layout.openings if o.wall == wall]
        spans = [(o.offset, o.width, o.sill, min(o.sill + o.height, H)) for o in ops]
        for i, (s0, s1, z0, z1) in enumerate(wall_segments(layout.wall_length(wall), H, spans)):
            meshes.append(_wall_box(layout, wall, s0, s1, z0, z1, t, f"wall_{wall}_{i}", layout.wall_material, labels))
        for j, o in enumerate(ops):
            mat = "glass" if o.kind == "window" else "door_wood"
            thick = 0.02 if o.kind == "window" else 0.04
            top = min(o.sill + o.height, H)
            meshes.append(_wall_box(layout, wall, o.offset, o.offset + o.width, o.sill, top, thick,
                                    f"{o.kind}_{wall}_{j}", mat, labels))
    if layout.details:
        meshes += _wall_details(layout, labels)
    for o in layout.objects:
        if not layout.details:
            meshes.append(box(o.name, o.material, o.x, o.y, o.w, o.d, o.z, o.h, o.rot, labels))
            continue
        c, s_ = math.cos(math.radians(o.rot)), math.sin(math.radians(o.rot))
        for pname, mat, lx, ly, pw, pd, pz, ph in object_parts(o):
            meshes.append(box(f"{o.name}:{pname}", mat or o.material, o.x + lx * c - ly * s_, o.y + lx * s_ + ly * c, pw, pd, pz, ph, o.rot, labels))
    if people:
        for p in layout.people:
            h = p.height
            for part, (w, d, z0, z1) in {"legs": (0.3, 0.2, 0.0, 0.5 * h), "torso": (0.42, 0.24, 0.5 * h, 0.82 * h),
                                         "head": (0.18, 0.2, 0.84 * h, h)}.items():
                meshes.append(box(f"{p.name}_{part}", "person", p.x, p.y, w, d, z0, z1 - z0, p.facing, labels))
    return meshes
