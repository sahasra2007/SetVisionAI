"""Continuity checks between shots/scenes of the same set: look (palette, brightness), prompt/spec and
layout (props moved, added, removed, re-materialled)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from .layout import Layout
from .report import Finding, sort_findings


def _lab_pixels(img: Image.Image, max_px: int = 20000) -> np.ndarray:
    a = np.array(img.convert("RGB").resize((160, 160)), np.float32) / 255.0
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)  # L 0..100, a/b about -128..127
    return lab[:max_px]


def palette(img: Image.Image, k: int = 5):
    """Dominant colours as (lab_centers (k,3), weights (k,))."""
    px = _lab_pixels(img)
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, lbl, ctr = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    return ctr, w


def _palette_delta(a, b) -> float:
    (ca, wa), (cb, wb) = a, b

    def one(c1, w1, c2):
        return float(sum(w * np.min(np.linalg.norm(c2 - c, axis=1)) for c, w in zip(c1, w1)))

    return 0.5 * (one(ca, wa, cb) + one(cb, wb, ca))


def compare_renders(a: Image.Image, b: Image.Image, max_palette_delta: float = 18.0,
                    max_brightness_diff: float = 12.0, max_contrast_diff: float = 12.0) -> dict:
    la, lb = _lab_pixels(a)[:, 0], _lab_pixels(b)[:, 0]
    pd = _palette_delta(palette(a), palette(b))
    out = {"palette_delta_e": pd, "brightness_diff": abs(float(la.mean() - lb.mean())),
           "contrast_diff": abs(float(la.std() - lb.std())), "findings": []}
    if pd > max_palette_delta:
        out["findings"].append(Finding("warning", "palette_shift", f"dominant colours differ (dE {pd:.1f} > {max_palette_delta})"))
    if out["brightness_diff"] > max_brightness_diff:
        out["findings"].append(Finding("info", "brightness_shift", f"overall brightness differs by {out['brightness_diff']:.1f} L units (time of day?)"))
    if out["contrast_diff"] > max_contrast_diff:
        out["findings"].append(Finding("info", "contrast_shift", f"contrast differs by {out['contrast_diff']:.1f} L units"))
    return out


def compare_specs(a, b) -> list[Finding]:
    """Style must stay; time/weather/mood/lens are allowed to change between scenes (reported as notes)."""
    out = []
    if a.style != b.style:
        out.append(Finding("warning", "style_changed", f"style {a.style!r} -> {b.style!r}"))
    for f in ("time", "weather", "mood", "lens_mm"):
        if getattr(a, f) != getattr(b, f):
            out.append(Finding("info", f"{f}_changed", f"{f} {getattr(a, f)!r} -> {getattr(b, f)!r}"))
    return out


def compare_layouts(a: Layout, b: Layout, move_tol: float = 0.15, allow=()) -> list[Finding]:
    """`allow`: object names that may legitimately change (props the action moves)."""
    out = []
    A, B = {o.name: o for o in a.objects}, {o.name: o for o in b.objects}
    for n in sorted(set(A) - set(B) - set(allow)):
        out.append(Finding("warning", "prop_removed", "prop is missing in the second layout", n))
    for n in sorted(set(B) - set(A) - set(allow)):
        out.append(Finding("warning", "prop_added", "prop appears only in the second layout", n))
    for n in sorted((set(A) & set(B)) - set(allow)):
        oa, ob = A[n], B[n]
        dist = math.hypot(oa.x - ob.x, oa.y - ob.y)
        if dist > move_tol:
            out.append(Finding("warning", "prop_moved", f"moved {dist:.2f} m", n))
        if abs(oa.rot - ob.rot) > 5:
            out.append(Finding("info", "prop_rotated", f"rotated {abs(oa.rot - ob.rot):.0f} degrees", n))
        if (oa.w, oa.d, oa.h) != (ob.w, ob.d, ob.h) or oa.material != ob.material:
            out.append(Finding("warning", "prop_changed", "size or material differs", n))
    if (a.wall_material, a.floor_material) != (b.wall_material, b.floor_material):
        out.append(Finding("warning", "surface_changed", "wall or floor material differs", "room"))
    if (a.width, a.depth, a.height) != (b.width, b.depth, b.height):
        out.append(Finding("error", "room_resized", "room dimensions differ between layouts", "room"))
    if len(a.openings) != len(b.openings):
        out.append(Finding("warning", "openings_changed", "different number of doors/windows", "room"))
    return out


def continuity_report(shots: list[dict], allow=()) -> list[Finding]:
    """shots: dicts with name and optional image / spec / layout. Everything is compared to the first shot."""
    ref, out = shots[0], []
    for s in shots[1:]:
        tag = f"{ref['name']} vs {s['name']}"
        if ref.get("image") is not None and s.get("image") is not None:
            for f in compare_renders(ref["image"], s["image"])["findings"]:
                out.append(Finding(f.level, f.code, f.message, tag))
        if ref.get("spec") and s.get("spec"):
            out += [Finding(f.level, f.code, f.message, tag) for f in compare_specs(ref["spec"], s["spec"])]
        if ref.get("layout") and s.get("layout"):
            out += [Finding(f.level, f.code, f.message, f"{tag}: {f.where}") for f in compare_layouts(ref["layout"], s["layout"], allow=allow)]
    return sort_findings(out)
