"""Layout safety & accessibility heuristics.

IMPORTANT: thresholds are configurable heuristics for early planning. They are NOT building-code,
fire-code or union-safety compliance. A qualified safety officer must sign off real sets.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .layout import Layout, Obj
from .report import Finding, sort_findings

DEFAULT_RULES = {
    "min_walkway": 0.6,        # m, narrowest passage that still counts as passable
    "comfy_walkway": 0.9,      # m, below this a passage is flagged as tight
    "door_clearance": 0.9,     # m of free floor in front of every door
    "door_min_width": 0.8,
    "door_min_height": 2.0,
    "camera_crew_radius": 0.8,  # m of free floor around each camera position
    "min_exits": 1,
    "second_exit_area": 40.0,  # m2 above which a second exit is recommended
    "min_ceiling": 2.4,
}
RES = 0.1  # occupancy-grid resolution (m)


def _rules(rules):
    return {**DEFAULT_RULES, **(rules or {})}


def blocks_walk(o: Obj) -> bool:
    return o.kind != "rug" and o.z < 1.8 and o.z + o.h > 0.15


def _rect_overlap(a, b, tol=0.0) -> bool:
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol


def _box_overlap(a, b, tol=0.02) -> bool:
    return all(a[i] < b[i + 3] - tol and b[i] < a[i + 3] - tol for i in range(3))


def _occupancy(layout: Layout) -> np.ndarray:
    nx, ny = int(math.ceil(layout.width / RES)), int(math.ceil(layout.depth / RES))
    mask = np.zeros((ny, nx), np.uint8)
    for o in layout.objects:
        if blocks_walk(o):
            pts = np.round(np.array(o.corners()) / RES).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
    return mask


def _free(mask: np.ndarray, radius: float) -> np.ndarray:
    k = max(int(math.ceil(radius / RES)), 0)
    if k == 0:
        return mask == 0
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return cv2.dilate(mask, ker) == 0


def _cell(x, y, shape):
    return min(max(int(y / RES), 0), shape[0] - 1), min(max(int(x / RES), 0), shape[1] - 1)


def _nearest_free(free, cell, max_cells):
    r0, c0 = cell
    for r in range(max_cells + 1):
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                if max(abs(dr), abs(dc)) != r:
                    continue
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < free.shape[0] and 0 <= cc < free.shape[1] and free[rr, cc]:
                    return rr, cc
    return None


def _connectivity(layout, points, radius, mask):
    """points: [(label, kind, x, y)] -> dict label -> component id (None if enclosed)."""
    free = _free(mask, radius)
    _, comp = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    out = {}
    for label, _, x, y in points:
        c = _nearest_free(free, _cell(x, y, free.shape), int(0.5 / RES))
        out[label] = int(comp[c]) if c else None
    return out


def check(layout: Layout, cameras=(), rules: dict | None = None) -> list[Finding]:
    R = _rules(rules)
    W, D, H = layout.width, layout.depth, layout.height
    out: list[Finding] = []

    if H < R["min_ceiling"]:
        out.append(Finding("warning", "low_ceiling", f"ceiling {H:.2f} m is below {R['min_ceiling']} m", "room"))
    doors = [o for o in layout.openings if o.kind == "door"]
    if len(doors) < R["min_exits"]:
        out.append(Finding("error", "no_exit", "the set has no door", "room"))
    elif W * D > R["second_exit_area"] and len(doors) < 2:
        out.append(Finding("warning", "single_exit", f"{W * D:.0f} m2 with one exit; consider a second exit", "room"))

    for o in layout.objects:  # bounds
        x0, y0, z0, x1, y1, z1 = o.aabb()
        if x0 < -1e-6 or y0 < -1e-6 or x1 > W + 1e-6 or y1 > D + 1e-6 or z1 > H + 1e-6:
            out.append(Finding("error", "out_of_bounds", "object extends outside the room", o.name))
    solid = [o for o in layout.objects if o.kind != "rug" and "stacked" not in o.tags]
    for i, a in enumerate(solid):  # overlaps
        for b in solid[i + 1:]:
            if _box_overlap(a.aabb(), b.aabb()):
                out.append(Finding("warning", "overlap", f"{a.name} intersects {b.name}", a.name))

    for j, op in enumerate(layout.openings):  # openings
        L = layout.wall_length(op.wall)
        tag = f"{op.kind} {op.wall}#{j}"
        if op.offset < 0 or op.offset + op.width > L + 1e-6 or op.sill + op.height > H + 1e-6:
            out.append(Finding("error", "opening_outside_wall", "opening does not fit in its wall", tag))
        if op.kind == "door":
            if op.width < R["door_min_width"]:
                out.append(Finding("warning", "narrow_door", f"door is {op.width:.2f} m wide", tag))
            if op.height < R["door_min_height"]:
                out.append(Finding("warning", "low_door", f"door is {op.height:.2f} m high", tag))
            zone = layout.opening_zone(op, R["door_clearance"])
            for o in layout.objects:
                if blocks_walk(o) and _rect_overlap(zone, o.aabb()[:2] + o.aabb()[3:5]):
                    out.append(Finding("error", "door_blocked", f"{o.name} is within {R['door_clearance']} m of the door", tag))
            for p in layout.people:
                if p.height + 0.1 > op.height and op.kind == "door":
                    out.append(Finding("warning", "head_clearance", f"{p.name} ({p.height} m) has under 10 cm above the door", tag))

    mask = _occupancy(layout)  # walkways
    for p in layout.people:
        c = _cell(p.x, p.y, mask.shape)
        if mask[c]:
            out.append(Finding("error", "person_in_prop", f"{p.name} is standing inside a prop", p.name))
    pts = [(f"door{j}", "door", *layout.opening_inside_point(op)) for j, op in enumerate(layout.openings) if op.kind == "door"]
    pts += [(p.name, "person", p.x, p.y) for p in layout.people]
    inside_cams = [c for c in cameras if 0 <= c.pos[0] <= W and 0 <= c.pos[1] <= D and c.pos[2] < H]
    pts += [(c.name, "camera", c.pos[0], c.pos[1]) for c in inside_cams]
    if len(pts) > 1 and doors:
        strict = _connectivity(layout, pts, R["min_walkway"] / 2, mask)
        comfy = _connectivity(layout, pts, R["comfy_walkway"] / 2, mask)
        ref_s, ref_c = strict[pts[0][0]], comfy[pts[0][0]]
        for label, kind, _, _ in pts[1:]:
            if ref_s is None or strict[label] != ref_s:
                out.append(Finding("error", "unreachable", f"{kind} {label} cannot be reached from the first door "
                                   f"with a {R['min_walkway']} m walkway", label))
            elif ref_c is None or comfy[label] != ref_c:
                out.append(Finding("warning", "tight_passage", f"{kind} {label} is only reachable through passages "
                                   f"narrower than {R['comfy_walkway']} m", label))

    for cam in cameras:  # camera & crew room
        x, y, z = cam.pos
        if not (0 <= x <= W and 0 <= y <= D):
            out.append(Finding("info", "camera_outside", "camera is outside the room (exterior shot)", cam.name))
            continue
        for o in layout.objects:
            x0, y0, z0, x1, y1, z1 = o.aabb()
            if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1:
                out.append(Finding("error", "camera_in_prop", f"camera is inside {o.name}", cam.name))
            elif blocks_walk(o) and z < 2.0 and math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) < R["camera_crew_radius"]:
                out.append(Finding("warning", "crew_space", f"{o.name} leaves under {R['camera_crew_radius']} m for the camera crew", cam.name))
    return sort_findings(out)


def rule_note() -> str:
    return "Planning heuristics only, not building-code or union-safety compliance; have a qualified safety officer review."
