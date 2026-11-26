"""A picture -> a room Layout, so the 3D room in section A matches the render in section B.

Before this, section A always built the room from the layout text in the *Plan a set* tab (the same room for every
render). Now the layout can be INFERRED from the picture:

  depth map (metres, perspective)  ->  room width and depth from the back wall, the camera placed at the front
  element masks (SAM) + names (CLIP) ->  one prop per object, sized and placed from where it is in the picture
  colours sampled from the picture  ->  wall, floor and every prop get the colour they have in the render
  windows / doors                   ->  openings in the matching wall
  a camera at the photographer's spot -> "Planned shots" and videos start from the render's own viewpoint

Honest limits: one picture gives no hidden surfaces, so the room is a clean blockout of what is visible (back wall
placed where the depth map says, side walls at the edges of the view). It is a layout you can edit, not a scan.

Layout convention (see layout.py): x = width, y = depth (north = away from the camera), z = up, metres.
The camera stands at the south wall looking north, so the picture's right is +x.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from .layout import Layout, Obj, Opening
from .walkable import disparity_to_distance

CAM_Y = 0.35        # camera is this far in from the south wall
CAM_H = 1.45        # eye height

# CLIP label -> (layout kind, depth in metres or None = from width, kind of placement)
#   "floor"   stands on the floor      "wall"  hangs on a wall      "ceiling" hangs from above
#   "opening" becomes a window/door    "rug"   lies flat
_KINDS = {
    "sofa": ("sofa", 0.9, "floor"), "armchair": ("armchair", 0.85, "floor"), "wing chair": ("armchair", 0.85, "floor"),
    "ottoman": ("generic", 0.6, "floor"), "chair": ("chair", 0.5, "floor"), "stool": ("chair", 0.4, "floor"),
    "bench": ("bench", 0.45, "floor"), "coffee table": ("table", 0.7, "floor"), "table": ("table", 0.9, "floor"),
    "side table": ("sidetable", 0.45, "floor"), "desk": ("desk", 0.75, "floor"), "bed": ("bed", 2.0, "floor"),
    "bookshelf": ("shelf", 0.35, "floor"), "cabinet": ("cabinet", 0.55, "floor"), "chest": ("cabinet", 0.5, "floor"),
    "wardrobe": ("cabinet", 0.6, "floor"), "piano": ("cabinet", 0.65, "floor"), "fireplace": ("generic", 0.5, "floor"),
    "stove": ("stove", 0.6, "floor"), "sink": ("generic", 0.55, "floor"), "lamp": ("lamp", None, "floor"),
    "candlestick": ("lamp", None, "floor"), "plant": ("plant", None, "floor"), "vase": ("vase", None, "floor"),
    "barrel": ("crate", None, "floor"), "crate": ("crate", None, "floor"), "box": ("crate", None, "floor"),
    "column": ("generic", None, "floor"), "pillar": ("generic", None, "floor"), "person": ("generic", 0.3, "floor"),
    "stage platform": ("generic", None, "floor"), "steps": ("generic", None, "floor"), "staircase": ("generic", 1.0, "floor"),
    "ladder": ("generic", 0.1, "floor"), "pipe": ("generic", 0.1, "wall"),
    "painting": ("picture", 0.05, "wall"), "mirror": ("mirror", 0.05, "wall"), "gilded mirror frame": ("mirror", 0.05, "wall"),
    "clock": ("clock", 0.08, "wall"), "wall sconce": ("lamp", 0.15, "wall"), "sign": ("picture", 0.04, "wall"),
    "flag": ("picture", 0.04, "wall"), "curtains": ("generic", 0.12, "wall"), "drapes": ("generic", 0.12, "wall"),
    "wooden wall": ("generic", 0.1, "wall"), "ceiling beam": ("generic", 0.2, "ceiling"),
    "chandelier": ("pendant", None, "ceiling"), "rug": ("generic", None, "rug"), "cushion": ("generic", 0.4, "floor"),
    "window": ("window", None, "opening"), "door": ("door", None, "opening"), "archway": ("door", None, "opening"),
    "balcony": ("generic", 0.6, "floor"), "railing": ("generic", 0.1, "floor"), "ship mast": ("generic", None, "floor"),
    "sail": ("generic", 0.05, "wall"), "rope rigging": ("generic", 0.05, "wall"),
}


def hex_material(rgb) -> str:
    """Colour sampled from the picture, stored as a material name that geometry3d.color_of understands."""
    r, g, b = (int(max(0, min(255, round(float(v))))) for v in rgb)
    return f"rgb_{r:02x}{g:02x}{b:02x}"


def _median_rgb(rgb: np.ndarray, mask: np.ndarray, fallback=(150, 150, 150)):
    if mask is None or mask.sum() < 20:
        return fallback
    return np.median(rgb[mask], axis=0)


def _muted(rgb, lift: float = 0.0):
    """Keep sampled colours out of pure black / white so the blockout stays readable."""
    a = np.clip(np.asarray(rgb, float), 18, 235)
    return a + (255 - a) * lift



def _floor_contact(v1: float, h: int, f: float) -> float | None:
    """Distance (metres along the view axis) of a floor point that appears at pixel row v1, from the camera height alone.
    This is the one metric cue a single picture has: a level camera at eye height sees the floor at row h/2 + f*CAM_H/Z."""
    dv = float(v1) - h / 2.0
    if dv < 0.04 * h:
        return None                                   # at or above the horizon: not a floor contact
    return float(np.clip(CAM_H * f / dv, 0.8, 14.0))


def _calibrate(samples: list, near: float, far: float):
    """Depth maps give only RELATIVE depth (1 = near, 0 = far). Turn d into metres with 1/Z = a*d + b, fitted to the
    floor-contact distances of the objects. Returns (a, b), or the old fixed guess when there is too little to go on."""
    near, far = min(near, 1.2), min(far, 6.5)                         # typical rooms are small: do not stretch every picture to 10 m
    a0, b0 = 1.0 / near - 1.0 / far, 1.0 / far
    pts = [(d, 1.0 / z) for d, z in samples if z]
    if not pts:
        return a0, b0
    ds, inv = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if len(pts) >= 2 and float(ds.max() - ds.min()) > 0.08:
        A = np.stack([ds, np.ones_like(ds)], axis=1)
        a, b = np.linalg.lstsq(A, inv, rcond=None)[0]
        if a > 0.05 and 1 / 40.0 <= b <= 1 / 2.5:
            return float(a), float(b)
    # one object (or an unusable fit): keep the far end as it was and let the object set the scale
    d0, i0 = float(np.median(ds)), float(np.median(inv))
    if d0 > 0.05 and i0 > b0:
        return float((i0 - b0) / d0), b0
    return a0, b0


def layout_from_image(image: Image.Image, depth: np.ndarray, masks: list, names: list | None = None, fov: float = 65.0,
                      near: float = 1.5, far: float = 10.0, room: str = "", name: str = "from_render") -> Layout:
    """image + depth (1 = near) + element masks/names -> Layout. Pure numpy/OpenCV, so it is tested without models."""
    img = image.convert("RGB")
    w, h = img.size
    rgb = np.array(img)
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    f = (w / 2.0) / math.tan(math.radians(fov) / 2.0)
    names = list(names or [])
    names += [f"element {i + 1}" for i in range(len(names), len(masks))]

    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m.astype(bool)

    # ---- metres: relative depth calibrated on where objects touch the floor (their rows give true distances)
    samples = []
    for m, label in zip(masks, names):
        m = m.astype(bool)
        ys, xs = np.where(m)
        if len(xs) < 30:
            continue
        place_ = _KINDS[label][2] if label in _KINDS else "floor"
        if place_ not in ("floor", "rug"):
            continue
        zc = _floor_contact(ys.max(), h, f)
        if zc is None or ys.max() >= h - 3:                          # contact out of view (cut by the frame): no usable distance
            continue
        band = m & (np.arange(h)[:, None] >= ys.max() - max(3, int(0.12 * (ys.max() - ys.min() + 1))))
        samples.append((float(np.median(d[band])), zc))
    a_cal, b_cal = _calibrate(samples, near, far)
    dist = np.clip(1.0 / (a_cal * d + b_cal), 0.8, 30.0)             # metres along the view axis

    # ---- the room: back wall where the far pixels are
    far_px = (d <= np.percentile(d, 12)) & ~union
    back = float(np.median(dist[far_px])) if far_px.sum() > 50 else float(np.percentile(dist, 90))
    back = float(np.clip(back, 2.2, max(far, 12.0)))
    width_at_back = 2.0 * back * math.tan(math.radians(fov) / 2.0)

    items = []   # (kind, label, placement, X, front_dist, w, h, z, depth, colour)
    openings_in = []
    for m, label in zip(masks, names):
        m = m.astype(bool)
        ys, xs = np.where(m)
        if len(xs) < 30:
            continue
        key = label if label in _KINDS else None
        kind, dep, place = _KINDS[key] if key else ("generic", None, "floor")
        zf = float(np.percentile(dist[m], 25))                       # the front of the object
        if place in ("floor", "rug"):
            zc = _floor_contact(ys.max(), h, f)                      # where it touches the floor says how far it is
            if zc is not None:
                zf = min(zf, zc) if ys.max() >= h - 3 else zc        # cut by the bottom of the frame: it is at least that near
        u0, u1, v0, v1 = xs.min(), xs.max(), ys.min(), ys.max()
        wm = float(np.clip((u1 - u0 + 1) / f * zf, 0.12, 5.0))
        X = ((u0 + u1) / 2.0 - w / 2.0) / f * zf
        ytop = -(v0 - h / 2.0) / f * zf + CAM_H
        ybot = -(v1 - h / 2.0) / f * zf + CAM_H
        hm = float(np.clip(ytop - ybot, 0.1, 2.9))
        z = max(0.0, ybot)
        if place in ("floor", "rug") and z < 0.35:                   # it stands on the floor
            hm, z = float(np.clip(ytop, 0.1, 2.9)), 0.0
        if place == "rug":
            hm, z = 0.02, 0.0
        if place == "ceiling":
            z = max(0.0, ybot)
        col = hex_material(_muted(_median_rgb(rgb, m)))
        if place == "opening":
            openings_in.append((kind, X, zf, wm, hm, z))
            continue
        if dep is None:
            dep = float(np.clip(0.6 * wm, 0.15, 1.0)) if place != "rug" else wm * 0.7
        items.append(dict(kind=kind, label=label, place=place, X=X, zf=zf, w=wm, h=hm, z=z, d=float(dep), mat=col))

    # ---- room size: the back wall and the view width, grown to hold every prop
    reach = max([abs(i["X"]) + i["w"] / 2 for i in items] + [width_at_back / 2]) + 0.25
    W = float(np.clip(2 * reach, 2.5, 14.0))
    D = float(np.clip(max(CAM_Y + back + 0.1, max([CAM_Y + i["zf"] + i["d"] for i in items if i["place"] != "wall"] + [0.0]) + 0.15), 2.5, 14.0))   # the room also holds every prop
    H = float(np.clip(CAM_H + back * math.tan(math.radians(fov) / 2.0 * h / w) * 1.0 + 0.2, 2.4, 3.6))

    # ---- colours of the walls and floor, from what the picture shows there
    wall_px = (d <= np.percentile(d, 25)) & ~union & (np.arange(h)[:, None] < h * 0.7)
    floor_px = np.zeros((h, w), bool)
    floor_px[int(h * 0.82):, int(w * 0.2):int(w * 0.8)] = True
    floor_px &= ~union
    wall_col = hex_material(_muted(_median_rgb(rgb, wall_px, (205, 200, 190)), 0.0))
    floor_col = hex_material(_muted(_median_rgb(rgb, floor_px, (125, 95, 70)), 0.0))

    lay = Layout(width=round(W, 2), depth=round(D, 2), height=round(H, 2), name=name, room_type=room or "room",
                 wall_material=wall_col, floor_material=floor_col)

    def place_wall_item(it, thin: float):
        """Hang something on the wall it is nearest to; returns (x, y, rot)."""
        if it["zf"] >= 0.7 * back or abs(it["X"]) < 0.4 * it["zf"]:
            return W / 2 + it["X"], D - thin / 2 - 0.02, 180.0               # far wall, faces the camera
        if it["X"] < 0:
            return thin / 2 + 0.02, CAM_Y + it["zf"], -90.0                  # west wall, faces east
        return W - thin / 2 - 0.02, CAM_Y + it["zf"], 90.0                   # east wall, faces west

    for it in items:
        x = W / 2 + it["X"]
        y = CAM_Y + it["zf"] + it["d"] / 2
        rot = 180.0                                                          # fronts face the camera
        if it["place"] == "wall":
            x, y, rot = place_wall_item(it, it["d"])
        elif it["place"] == "floor" and abs(it["X"]) > 0.45 * it["zf"]:
            rot = -90.0 if it["X"] < 0 else 90.0                             # side props face the room's centre
        x = float(np.clip(x, it["w"] / 2 + 0.05, W - it["w"] / 2 - 0.05))
        y = float(np.clip(y, it["d"] / 2 + 0.05, D - it["d"] / 2 - 0.05))
        if it["place"] == "ceiling":
            z = float(np.clip(it["z"], 0.8, H - 0.1))
            it["h"] = float(np.clip(H - z - 0.02, 0.1, 1.5))
            it["z"] = H - it["h"] - 0.02
        lay.objects.append(Obj(name=it["label"], kind=it["kind"], x=round(x, 3), y=round(y, 3), w=round(it["w"], 3),
                               d=round(it["d"], 3), h=round(it["h"], 3), z=round(it["z"], 3), rot=rot, material=it["mat"],
                               tags=["from_render"]))

    for kind, X, zf, wm, hm, z in openings_in:
        width = float(np.clip(wm, 0.6, 2.6))
        if zf >= 0.7 * back or abs(X) < 0.4 * zf:
            wall, centre, length = "north", W / 2 + X, W
        elif X < 0:
            wall, centre, length = "west", CAM_Y + zf, D
        else:
            wall, centre, length = "east", CAM_Y + zf, D
        off = float(np.clip(centre - width / 2, 0.05, max(0.05, length - width - 0.05)))
        if kind == "window":
            sill = float(np.clip(z, 0.5, 1.4))
            lay.openings.append(Opening(kind="window", wall=wall, offset=round(off, 2), width=round(width, 2),
                                        height=round(float(np.clip(hm, 0.5, H - sill - 0.2)), 2), sill=round(sill, 2)))
        else:
            lay.openings.append(Opening(kind="door", wall=wall, offset=round(off, 2), width=round(float(np.clip(width, 0.8, 1.2)), 2),
                                        height=round(float(np.clip(hm, 1.9, min(2.4, H - 0.2))), 2), sill=0.0))

    lens = (36.0 / 2.0) / math.tan(math.radians(fov) / 2.0)
    lay.cameras = [dict(name="from_render", pos=[round(W / 2, 2), CAM_Y, CAM_H], target=[round(W / 2, 2), CAM_Y + 5.0, CAM_H],
                        lens_mm=round(lens, 1))]
    lay.validate()
    return lay


def infer_layout(image: Image.Image, depth: np.ndarray, fov: float = 65.0, far: float = 10.0, max_elems: int = 14):
    """Full pipeline with the models (SAM masks, CLIP names, CLIP room type); each one falls back quietly.
    -> (Layout, number of props found)."""
    from . import photo_match, walkable

    masks, _method = walkable.segment_elements(image, depth, max_elems=max_elems)
    names = walkable.label_elements(image, masks) if masks else []
    room = photo_match.room_type(image)
    lay = layout_from_image(image, depth, masks, names, fov=fov, far=far, room=room)
    return lay, len(lay.objects) + len(lay.openings)
