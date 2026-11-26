"""Sketch/render -> a 3D scene you can walk through, with every element as its own object.

Pipeline (the heavy models are only imported when used):
  render (ControlNet)  ->  depth (Depth Anything)  ->  elements (SAM masks, or depth bands as a fallback)
  ->  layered scene: a background with the elements cut out and filled in behind them,
      plus each element as a closed solid (front surface from depth, flat back, side walls)
  ->  one GLB with a named node per element, and a self-contained web viewer (setd/viewer.py).

Honest limits: this is built from ONE picture. What the picture never showed (the back of the sofa, the wall behind
it) is guessed: the back of an element repeats its front colours, and what is behind an element is smeared in from
its surroundings. It is a good "walk into the picture and look around" tool, not a full reconstruction.

Convention: glTF space, Y up, the camera starts at the origin looking down -Z; everything is in metres.
"""
from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Words CLIP chooses from when naming elements (extend with your art department's vocabulary).
VOCAB = [
    "sofa", "armchair", "chair", "coffee table", "table", "desk", "bed", "bookshelf", "cabinet", "chest", "lamp",
    "chandelier", "wall sconce", "candlestick", "curtains", "window", "door", "archway", "staircase", "ladder",
    "barrel", "crate", "box", "ship mast", "sail", "rope rigging", "railing", "balcony", "fireplace", "mirror",
    "painting", "plant", "rug", "column", "pillar", "flag", "person", "stage platform", "steps", "bench", "stool",
    "piano", "wardrobe", "ottoman", "wing chair", "side table", "gilded mirror frame", "drapes", "vase", "clock", "stove", "sink", "pipe", "sign", "cushion", "wooden wall", "ceiling beam",
]


# ----------------------------------------------------------------------------- geometry helpers
def disparity_to_distance(disp: np.ndarray, near: float = 1.5, far: float = 10.0) -> np.ndarray:
    """Relative depth (1 = nearest, 0 = farthest, as Depth Anything gives it) -> distance in metres in [near, far].
    Linear in disparity, so far things are squeezed together like in a real camera."""
    d = np.clip(disp.astype(np.float32), 0.0, 1.0)
    return far / (1.0 + d * (far / near - 1.0))


def unproject(dist: np.ndarray, w: int, h: int, fov_deg: float, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """Pixel grid + distance along the view axis -> 3D points (…,3). Perspective, so walking forward behaves correctly."""
    f = (w / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    x = (us - w / 2.0) / f * dist
    y = -(vs - h / 2.0) / f * dist
    return np.stack([x, y, -dist], axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------- choosing the elements
def select_masks(masks: list, scores: list | None = None, max_elems: int = 20, min_frac: float = 0.008,
                 max_frac: float = 0.30, part_overlap: float = 0.6, depth: np.ndarray | None = None,
                 max_depth_std: float = 0.12, min_fill: float = 0.3) -> list[np.ndarray]:
    """Many overlapping SAM masks -> a few NON-overlapping whole objects.

    Huge masks (walls, floor, "everything") stay background. With `depth`, masks that span a big range of distances
    (a floor, a wall running into the distance) are not single objects and stay background too, and thin slivers
    (low fill of their bounding box) are skipped. Biggest remaining masks win; a mask mostly covered by an earlier one
    is a part of it (a cushion of a sofa) and is dropped, so the sofa stays one element."""
    if not masks:
        return []
    shape = masks[0].shape
    total = float(shape[0] * shape[1])
    order = sorted(range(len(masks)), key=lambda i: -int(masks[i].sum()))
    taken = np.zeros(shape, bool)
    out: list[np.ndarray] = []
    for i in order:
        m = masks[i].astype(bool)
        a = m.sum() / total
        if a < min_frac or a > max_frac:
            continue
        if depth is not None and float(np.std(depth[m])) > max_depth_std:
            continue
        ys, xs = np.where(m)
        if m.sum() < min_fill * (np.ptp(ys) + 1) * (np.ptp(xs) + 1):
            continue
        if (m & taken).sum() > part_overlap * m.sum():
            continue
        m = m & ~taken
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))  # keep the largest piece only
        m = lab == k
        if m.sum() / total < min_frac:
            continue
        out.append(m)
        taken |= m
        if len(out) >= max_elems:
            break
    return out


def segment_by_depth(depth: np.ndarray, bands: int = 6, min_frac: float = 0.01, max_frac: float = 0.35) -> list[np.ndarray]:
    """No-model fallback: split the picture into depth bands and keep each sizeable connected blob as an 'element'."""
    q = np.minimum((depth * bands).astype(int), bands - 1)
    h, w = depth.shape
    masks = []
    for b in range(bands):
        m = (q == b).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA] / float(h * w)
            if min_frac <= a <= max_frac:
                masks.append(lab == k)
    return select_masks(masks, min_frac=min_frac, max_frac=max_frac, min_fill=0.0)


_SEG: dict = {}


def segment_elements(image: Image.Image, depth: np.ndarray, max_elems: int = 20) -> tuple[list[np.ndarray], str]:
    """-> (masks at image size, method used). Uses SAM through transformers; falls back to depth bands if unavailable."""
    w, h = image.size
    try:
        from transformers import pipeline

        if "sam" not in _SEG:
            _SEG["sam"] = pipeline("mask-generation", model="facebook/sam-vit-base", points_per_batch=64)
        small = image.convert("RGB")
        if max(small.size) > 1024:
            small.thumbnail((1024, 1024))
        res = _SEG["sam"](small, points_per_side=24, pred_iou_thresh=0.86, stability_score_thresh=0.9)
        raw = [np.array(m, bool) for m in res["masks"]]
        raw = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) for m in raw]
        masks = select_masks(raw, max_elems=max_elems, depth=depth)
        if masks:
            return masks, "SAM"
    except Exception as e:  # noqa: BLE001
        print(f"[walkable] SAM unavailable ({type(e).__name__}: {e}); using depth bands")
    return segment_by_depth(depth)[:max_elems], "depth bands"


def label_elements(image: Image.Image, masks: list[np.ndarray], vocab: list[str] | None = None) -> list[str]:
    """Name each element with CLIP zero-shot. Returns 'element 3' style names if CLIP can't load."""
    names = [f"element {i + 1}" for i in range(len(masks))]
    try:
        from transformers import pipeline

        if "clip" not in _SEG:
            _SEG["clip"] = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
        rgb = np.array(image.convert("RGB"))
        for i, m in enumerate(masks):
            ys, xs = np.where(m)
            crop = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
            crop[~m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]] = 255
            res = _SEG["clip"](Image.fromarray(crop), candidate_labels=vocab or VOCAB,
                               hypothesis_template="a photo of a {} in a room")
            if res[0]["score"] >= 0.2:  # unsure -> keep the generic name rather than a wrong one
                names[i] = res[0]["label"]
    except Exception as e:  # noqa: BLE001
        print(f"[walkable] CLIP labels unavailable ({type(e).__name__}: {e})")
    return names


# ----------------------------------------------------------------------------- the scene
@dataclass
class Primitive:
    pos: np.ndarray          # (N,3) float32
    uv: np.ndarray           # (N,2) float32
    idx: np.ndarray          # (M*3,) uint32
    image: int               # index into Scene.images
    tint: float = 1.0        # multiplies the colours (the hidden back and sides are darker)


@dataclass
class Node:
    name: str
    prims: list[Primitive]
    info: dict = field(default_factory=dict)  # label, centre, size... (shown in the viewer)


@dataclass
class Scene:
    nodes: list[Node]
    images: list[Image.Image]
    fov: float
    aspect: float


def _grid_faces(ok: np.ndarray, disp: np.ndarray | None = None, cut: float = 1.0) -> np.ndarray:
    """ok: (ny,nx) bool = vertex usable. Returns triangles (K,3) over quads whose 4 corners are all usable and
    (if disp is given) whose corners' relative depth differs by at most `cut`."""
    ny, nx = ok.shape
    q = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    if disp is not None:
        c = np.stack([disp[:-1, :-1], disp[:-1, 1:], disp[1:, :-1], disp[1:, 1:]])
        q &= (c.max(0) - c.min(0)) <= cut
    r, c = np.where(q)
    a = r * nx + c
    b, e, f = a + 1, a + nx, a + nx + 1
    return np.concatenate([np.stack([a, e, f], 1), np.stack([a, f, b], 1)]).astype(np.uint32)


def _compact(pos, uv, tris):
    """Drop unused vertices so each primitive only carries what it draws."""
    used = np.unique(tris)
    remap = np.full(len(pos), -1, np.int64)
    remap[used] = np.arange(len(used))
    return pos[used], uv[used], remap[tris].astype(np.uint32)


def _boundary_edges(tris: np.ndarray) -> np.ndarray:
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key[:, 0].astype(np.int64) * (key.max() + 1) + key[:, 1], return_inverse=True, return_counts=True)
    return e[cnt[inv] == 1]


def _closed_solid(pos, uv, tris, thickness):
    """Front surface -> add a flat back and side walls so the object is solid when you walk around it."""
    z_back = float(pos[:, 2].min()) - thickness
    n = len(pos)
    back = pos.copy()
    back[:, 2] = z_back
    back_tris = tris[:, ::-1] + n
    edges = _boundary_edges(tris)
    a, b = edges[:, 0].astype(np.int64), edges[:, 1].astype(np.int64)
    sides = np.concatenate([np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)]).astype(np.uint32)
    p2 = np.concatenate([pos, back])
    uv2 = np.concatenate([uv, uv])
    return p2, uv2, np.concatenate([back_tris, sides]).astype(np.uint32)


def build_scene(image: Image.Image, depth: np.ndarray, masks: list[np.ndarray] | None = None,
                names: list[str] | None = None, fov: float = 65.0, near: float = 1.5, far: float = 10.0,
                step: int = 4, solidity: float = 0.6, cut: float = 0.2, tex: Image.Image | None = None) -> Scene:
    """image + depth (+ element masks) -> layered Scene.

    tex: an optional sharper (bigger) version of `image`, used for the colours. Geometry still comes from `image`
    and `depth`; texture coordinates are 0..1, so the two sizes do not need to match.

    near/far: metres from the camera to the nearest and farthest thing. step: pixels per mesh cell (smaller = finer,
    heavier). solidity: 0 = elements are flat cut-outs, 1 = they keep all the depth detail the estimator found.
    cut: a face is dropped when its corners differ by more than this much of the whole near-to-far range (0..1). Low =
    holes everywhere on noisy depth; high = a rubber sheet stretched between a near object and the far wall."""
    img = image.convert("RGB")
    w, h = img.size
    rgb = np.array(img)
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    d = cv2.GaussianBlur(d, (0, 0), 1.2)
    masks = masks or []
    names = names or [f"element {i + 1}" for i in range(len(masks))]

    # --- background: elements removed, what was behind them guessed from the surroundings
    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m
    union_d = cv2.dilate(union.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    bg_rgb = rgb
    bg_d = d
    if union_d.any():
        bg_rgb = cv2.inpaint(rgb, union_d.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        d16 = (d * 65535).astype(np.uint16)
        bg_d = cv2.inpaint(d16, union_d.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32) / 65535.0
        bg_d = np.minimum(bg_d, d)  # never put background in front of the element that was cut out of it

    xs, ys = np.arange(0, w, step), np.arange(0, h, step)
    nx, ny = len(xs), len(ys)
    gx, gy = np.meshgrid(xs, ys)
    uv = np.stack([gx / w, gy / h], -1).reshape(-1, 2).astype(np.float32)

    # geometry lives on the mesh grid: average the depth down to it, then smooth without blurring real edges
    def to_grid(m):
        g = cv2.resize(m, (nx, ny), interpolation=cv2.INTER_AREA)
        return cv2.bilateralFilter(g, 5, 0.08, 3)

    d_grid, bg_grid = to_grid(d), to_grid(bg_d)

    def surface(disp_grid):
        dist = disparity_to_distance(disp_grid, near, far)
        return dist, unproject(dist, w, h, fov, gx.astype(np.float32), gy.astype(np.float32)).reshape(-1, 3)

    all_ok = np.ones((ny, nx), bool)
    nodes: list[Node] = []
    dist_bg, pos_bg = surface(bg_grid)
    tris = _grid_faces(all_ok, bg_grid, cut)
    p, u, t = _compact(pos_bg, uv, tris)
    nodes.append(Node("background", [Primitive(p, u, t, image=0)], {"label": "background (walls, floor, far things)"}))

    # --- elements
    for k, m in enumerate(masks):
        name = f"{k + 1:02d}_{names[k].replace(' ', '_')}"
        dist_all, _ = surface(d_grid)
        mg = m[gy, gx]
        mg = cv2.dilate(mg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)  # 1 cell of overlap: no cracks
        if mg.sum() < 4:
            continue
        med = float(np.median(dist_all[mg]))
        dist_e = med + (dist_all - med) * solidity
        pos_e = unproject(dist_e, w, h, fov, gx.astype(np.float32), gy.astype(np.float32)).reshape(-1, 3)
        faces = _grid_faces(mg, d_grid, cut)
        if len(faces) == 0:
            continue
        front = _compact(pos_e, uv, faces)
        width_m = float(np.ptp(front[0][:, 0]))
        thick = float(np.clip(0.4 * width_m, 0.1, 1.2))
        sp, su, st = _closed_solid(*front, thickness=thick)
        # front keeps its colours; the back + side walls (guessed) are one darker primitive
        front_prim = Primitive(front[0], front[1], front[2], image=1)
        hidden_prim = Primitive(sp, su, st, image=1, tint=0.6)
        lo, hi = front[0].min(0), front[0].max(0)
        centre = ((lo + hi) / 2).tolist()
        nodes.append(Node(name, [front_prim, hidden_prim], {
            "label": names[k], "centre": centre, "size": (hi - lo).tolist(), "thickness": thick,
            "distance": float(med)}))
    tex_img = img
    bg_img = Image.fromarray(bg_rgb)
    if tex is not None and tex.size != img.size:
        tex_img = tex.convert("RGB")
        if union_d.any():  # keep the sharp picture everywhere, and the filled-in guess only where elements were cut out
            tw, th = tex_img.size
            sharp = np.array(tex_img)
            fill = cv2.resize(bg_rgb, (tw, th), interpolation=cv2.INTER_CUBIC)
            hole = cv2.resize(union_d.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST).astype(bool)
            sharp[hole] = fill[hole]
            bg_img = Image.fromarray(sharp)
        else:
            bg_img = tex_img
    return Scene(nodes, [bg_img, tex_img], fov, w / h)


# ----------------------------------------------------------------------------- GLB writer
def _pad(b: bytes, fill: bytes = b"\x00") -> bytes:
    return b + fill * ((-len(b)) % 4)


def scene_to_glb(scene: Scene, path) -> dict:
    """Write the scene as a binary glTF (named node per element, unlit textured materials). Returns the element list."""
    blob = b""
    views, accessors, meshes, nodes, materials = [], [], [], [], []

    def add_view(data: bytes, target=None) -> int:
        nonlocal blob
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        blob += _pad(data)
        return len(views) - 1

    img_views = []
    for im in scene.images:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=94, subsampling=0)  # sharp but ~10x smaller than PNG
        img_views.append(add_view(buf.getvalue()))
    mat_for: dict = {}
    for node in scene.nodes:
        prims = []
        for pr in node.prims:
            key = (pr.image, round(pr.tint, 3))
            if key not in mat_for:
                materials.append({"name": f"tex{pr.image}_{pr.tint:.2f}", "doubleSided": True,
                                  "extensions": {"KHR_materials_unlit": {}},
                                  "pbrMetallicRoughness": {"baseColorTexture": {"index": pr.image},
                                                           "baseColorFactor": [pr.tint, pr.tint, pr.tint, 1.0],
                                                           "metallicFactor": 0.0, "roughnessFactor": 1.0}})
                mat_for[key] = len(materials) - 1
            pos = pr.pos.astype("<f4")
            va = add_view(pos.tobytes(), 34962)
            vu = add_view(pr.uv.astype("<f4").tobytes(), 34962)
            vi = add_view(pr.idx.astype("<u4").tobytes(), 34963)
            a0 = len(accessors)
            accessors += [{"bufferView": va, "componentType": 5126, "count": len(pos), "type": "VEC3",
                           "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
                          {"bufferView": vu, "componentType": 5126, "count": len(pos), "type": "VEC2"},
                          {"bufferView": vi, "componentType": 5125, "count": int(pr.idx.size), "type": "SCALAR"}]
            prims.append({"attributes": {"POSITION": a0, "TEXCOORD_0": a0 + 1}, "indices": a0 + 2, "material": mat_for[key]})
        meshes.append({"name": node.name, "primitives": prims})
        nodes.append({"name": node.name, "mesh": len(meshes) - 1})
    doc = {"asset": {"version": "2.0", "generator": "setd-walkable"}, "extensionsUsed": ["KHR_materials_unlit"],
           "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
           "materials": materials, "textures": [{"source": i, "sampler": 0} for i in range(len(scene.images))],
           "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
           "images": [{"bufferView": v, "mimeType": "image/jpeg"} for v in img_views],
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(blob)
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                           + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return {n.name: n.info for n in scene.nodes}


# ----------------------------------------------------------------------------- one-call pipeline
def make_walkable(image: Image.Image, depth: np.ndarray, out_dir, name_elements: bool = True, max_elems: int = 16,
                  fov: float = 65.0, near: float = 1.5, far: float = 10.0, step: int = 4, solidity: float = 0.6,
                  cut: float = 0.2, title: str = "SetVisionAI walk-through", texture: Image.Image | None = None) -> dict:
    """image + depth -> {glb, html, page, elements, method, scene}. Writes walkthrough.glb and walkthrough.html to out_dir."""
    from .viewer import viewer_html

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    masks, method = segment_elements(image, depth, max_elems=max_elems)
    names = label_elements(image, masks) if (name_elements and masks) else None
    scene = build_scene(image, depth, masks, names, fov=fov, near=near, far=far, step=step, solidity=solidity, cut=cut,
                        tex=texture)
    glb = out / "walkthrough.glb"
    elements = scene_to_glb(scene, glb)
    page = viewer_html(glb, elements, fov, scene.aspect, title)
    html_path = out / "walkthrough.html"
    html_path.write_text(page, encoding="utf-8")
    return {"glb": str(glb), "html": str(html_path), "page": page, "elements": elements, "method": method, "scene": scene}
