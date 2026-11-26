"""Paint a render onto the 3D room.

The render was made from a known camera looking at a known layout, so every visible surface patch of the room can be
looked up in the picture: project it through the camera and read the pixel. Patches the camera could not see keep a
plain shaded colour. The result is a GLB you can rotate in the browser; it looks right near the original viewpoint and
shows plain colour where the picture has nothing to say (behind objects, behind the camera).

Caveat: the AI render does not follow the sketch lines perfectly, so painted details can sit a little off their surface.
"""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import Camera, project, rasterize
from .geometry3d import build_meshes, color_of
from .layout import Layout

_LIGHT = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])


def _yup(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def _pad(b: bytes, fill: bytes = b"\x00") -> bytes:
    return b + fill * ((-len(b)) % 4)


def textured_room_glb(layout: Layout, cam: Camera, image: Image.Image, path, cell: float = 0.2) -> float:
    """Write `path` (GLB). Returns the fraction of the room's surface area that got painted from the image."""
    img = image.convert("RGB")
    W, H = img.size
    meshes = build_meshes(layout, ceiling=not cam.no_ceiling)
    depth = rasterize(meshes, cam, (W, H)).depth  # what the camera actually saw (nearest surface per pixel)

    tp, tu, ti = [], [], []   # painted patches: positions, uvs, triangle indices
    cp, cc, ci = [], [], []   # unpainted patches: positions, vertex colours, indices
    area_t = area_all = 0.0
    for m in meshes:
        if m.name == "ceiling":
            continue  # hidden in the viewer so you can see inside (it still blocks the depth test above)
        col = np.array(color_of(m.material))
        for i in range(0, len(m.faces) - 1, 2):  # each box face = 2 triangles (a,b,c) + (a,c,d)
            a, b, c, d = (m.verts[j] for j in (m.faces[i][0], m.faces[i][1], m.faces[i][2], m.faces[i + 1][2]))
            ab, ad = b - a, d - a
            nrm = np.cross(ab, ad)
            nl = np.linalg.norm(nrm)
            if nl < 1e-9:
                continue
            shade = 0.45 + 0.55 * abs(float(np.dot(nrm / nl, _LIGHT)))
            n1, n2 = max(1, math.ceil(np.linalg.norm(ab) / cell)), max(1, math.ceil(np.linalg.norm(ad) / cell))
            ss, tt = np.linspace(0, 1, n1 + 1), np.linspace(0, 1, n2 + 1)
            grid = a + ss[:, None, None] * ab + tt[None, :, None] * ad            # (n1+1, n2+1, 3)
            u, v, z = project(grid.reshape(-1, 3), cam, (W, H))
            u, v, z = (x.reshape(n1 + 1, n2 + 1) for x in (u, v, z))
            cell_area = nl / (n1 * n2)
            for p in range(n1):
                for q in range(n2):
                    corners = [(p, q), (p + 1, q), (p + 1, q + 1), (p, q + 1)]
                    cu, cv, cz = (np.array([arr[k] for k in corners]) for arr in (u, v, z))
                    area_all += cell_area
                    seen = bool(np.all(np.isfinite(cz)) and np.all((cu >= 0) & (cu < W - 1) & (cv >= 0) & (cv < H - 1)))
                    if seen:  # is the patch's centre the nearest thing along its camera ray?
                        mu, mv, mz = cu.mean(), cv.mean(), cz.mean()
                        seen = mz <= depth[int(mv), int(mu)] + 0.06 + 0.03 * mz
                    pts = np.array([grid[k] for k in corners])
                    if seen:
                        base = len(tp) * 4
                        tp.append(pts)
                        tu.append(np.stack([cu / W, cv / H], axis=1))
                        ti.append([base, base + 1, base + 2, base, base + 2, base + 3])
                        area_t += cell_area
                    else:
                        base = len(cp) * 4
                        cp.append(pts)
                        cc.append(np.repeat((col * shade)[None, :], 4, axis=0))
                        ci.append([base, base + 1, base + 2, base, base + 2, base + 3])

    chunks, views, accessors, prims = [], [], [], []

    def add(data: bytes, target=None) -> int:
        views.append({"buffer": 0, "byteOffset": sum(len(_pad(c)) for c in chunks), "byteLength": len(data),
                      **({"target": target} if target else {})})
        chunks.append(data)
        return len(views) - 1

    def accessor(view, comp, count, typ, **extra) -> int:
        accessors.append({"bufferView": view, "componentType": comp, "count": count, "type": typ, **extra})
        return len(accessors) - 1

    if tp:
        pos = _yup(np.concatenate(tp)).astype("<f4")
        uv = np.concatenate(tu).astype("<f4")
        idx = np.array(ti, dtype="<u4").reshape(-1)
        pa = accessor(add(pos.tobytes(), 34962), 5126, len(pos), "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist())
        ua = accessor(add(uv.tobytes(), 34962), 5126, len(uv), "VEC2")
        ia = accessor(add(idx.tobytes(), 34963), 5125, len(idx), "SCALAR")
        prims.append({"attributes": {"POSITION": pa, "TEXCOORD_0": ua}, "indices": ia, "material": 0})
    if cp:
        pos = _yup(np.concatenate(cp)).astype("<f4")
        colr = np.concatenate(cc).astype("<f4")
        idx = np.array(ci, dtype="<u4").reshape(-1)
        pa = accessor(add(pos.tobytes(), 34962), 5126, len(pos), "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist())
        ca = accessor(add(colr.tobytes(), 34962), 5126, len(colr), "VEC3")
        ia = accessor(add(idx.tobytes(), 34963), 5125, len(idx), "SCALAR")
        prims.append({"attributes": {"POSITION": pa, "COLOR_0": ca}, "indices": ia, "material": 1})
    png = io.BytesIO()
    img.save(png, "PNG")
    img_view = add(png.getvalue())

    blob = b"".join(_pad(c) for c in chunks)
    unlit = {"KHR_materials_unlit": {}}
    doc = {
        "asset": {"version": "2.0", "generator": "setd"}, "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "room"}],
        "meshes": [{"primitives": prims}],
        "materials": [{"doubleSided": True, "extensions": unlit,
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 1.0}},
                      {"doubleSided": True, "extensions": unlit,
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 1.0}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": img_view, "mimeType": "image/png"}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(blob)
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                           + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return area_t / max(area_all, 1e-9)
