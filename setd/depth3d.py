"""Single image -> depth -> 2.5D relief mesh (OBJ). A quick "sketch/render to 3D" that needs no layout.

estimate_depth() downloads a pretrained depth model on first use (needs torch + transformers).
The mesh is a textured height-field: good for parallax and camera moves of a few degrees, not a
full 3D reconstruction (nothing behind objects exists).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Base-hf"  # Base: noticeably cleaner outlines than Small, still fits a T4


_PIPES: dict = {}


def estimate_depth(image: Image.Image, model: str = DEPTH_MODEL) -> np.ndarray:
    """-> float32 (H, W) in [0, 1], 1 = near. The model is downloaded once and kept in memory."""
    from transformers import pipeline

    if model not in _PIPES:
        _PIPES[model] = pipeline("depth-estimation", model=model)
    out = _PIPES[model](image.convert("RGB"))["predicted_depth"]
    d = np.array(out.squeeze().cpu() if hasattr(out, "cpu") else out, np.float32)
    d = cv2.resize(d, image.size, interpolation=cv2.INTER_CUBIC)
    return (d - d.min()) / max(float(d.max() - d.min()), 1e-6)


def relief_obj(image: Image.Image, depth: np.ndarray, path, step: int = 6, relief: float = 0.5) -> None:
    """Write path.obj + path.mtl + path.png (texture). `relief` = how far near parts stick out (x image width)."""
    path = Path(path)
    img = image.convert("RGB")
    w, h = img.size
    d = cv2.resize(depth.astype(np.float32), (w, h))
    xs, ys = np.arange(0, w, step), np.arange(0, h, step)
    nx, ny = len(xs), len(ys)
    img.save(path.with_suffix(".png"))
    path.with_suffix(".mtl").write_text(f"newmtl tex\nKd 1 1 1\nmap_Kd {path.with_suffix('.png').name}\n")
    lines = [f"mtllib {path.with_suffix('.mtl').name}", "usemtl tex"]
    for y in ys:
        for x in xs:
            lines.append(f"v {x / w - 0.5:.5f} {0.5 - y / h:.5f} {d[y, x] * relief:.5f}")
    lines += [f"vt {x / w:.5f} {1 - y / h:.5f}" for y in ys for x in xs]
    for r in range(ny - 1):
        for c in range(nx - 1):
            a = r * nx + c + 1
            b, cc, dd = a + 1, a + nx + 1, a + nx
            lines += [f"f {a}/{a} {dd}/{dd} {cc}/{cc}", f"f {a}/{a} {cc}/{cc} {b}/{b}"]
    path.write_text("\n".join(lines) + "\n")


def relief_glb(image: Image.Image, depth: np.ndarray, path, step: int = 6, relief: float = 0.35, cut: float = 0.3) -> None:
    """Textured, unlit GLB height-field of a picture, viewable and rotatable in browsers (Gradio Model3D).

    `relief`: how far the nearest parts stick out (picture width = 1 unit tall = 1/aspect).
    `cut`: faces spanning more than this fraction of the depth range are dropped (these show as white holes:
    a single picture cannot see behind objects). Higher = fewer holes but more stretching."""
    import io
    import json
    import struct

    img = image.convert("RGB")
    w, h = img.size
    d = cv2.resize(depth.astype(np.float32), (w, h))
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    xs, ys = np.arange(0, w, step), np.arange(0, h, step)
    nx, ny = len(xs), len(ys)
    gx, gy = np.meshgrid(xs, ys)
    pos = np.stack([(gx / w - 0.5) * (w / h), 0.5 - gy / h, d[gy, gx] * relief], axis=-1).reshape(-1, 3).astype("<f4")
    uv = np.stack([gx / w, gy / h], axis=-1).reshape(-1, 2).astype("<f4")
    dz = d[gy, gx]
    tris = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            a, b, e, f = r * nx + c, r * nx + c + 1, (r + 1) * nx + c, (r + 1) * nx + c + 1
            for t in ((a, e, f), (a, f, b)):
                z = dz.reshape(-1)[list(t)]
                if z.max() - z.min() <= cut:
                    tris.append(t)
    idx = np.array(tris, dtype="<u4").reshape(-1)
    png = io.BytesIO()
    img.save(png, "PNG")

    def pad(b: bytes) -> bytes:
        return b + b"\x00" * ((-len(b)) % 4)

    chunks = [pos.tobytes(), uv.tobytes(), idx.tobytes(), png.getvalue()]
    blob, views, off = b"", [], 0
    for k, ch in enumerate(chunks):
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(ch)}
        if k < 3:
            v["target"] = 34963 if k == 2 else 34962
        views.append(v)
        blob += pad(ch)
        off = len(blob)
    doc = {
        "asset": {"version": "2.0", "generator": "setd"}, "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "relief"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"doubleSided": True, "extensions": {"KHR_materials_unlit": {}},
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 1.0}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
        "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    js = pad(json.dumps(doc, separators=(",", ":")).encode()).replace(b"\x00", b" ")
    total = 12 + 8 + len(js) + 8 + len(blob)
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                           + struct.pack("<II", len(blob), 0x004E4942) + blob)
