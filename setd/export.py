"""Export a layout's 3D scene for Blender / Unreal / SketchUp-style tools.

  OBJ (+MTL)   widely supported (Blender, Unreal via import, SketchUp versions that import OBJ)
  GLB (glTF)   Blender, Unreal (glTF importer), web viewers
  Blender .py  a script that rebuilds the scene (Z-up) plus the planned cameras; run inside Blender
Both OBJ and GLB are written Y-up (the convention of those formats); `scale` converts units
(1.0 = metres; use 100 for Unreal's centimetres).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .geometry3d import Mesh, color_of


def _yup(v: np.ndarray, scale: float) -> np.ndarray:
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1) * scale


def to_obj(meshes: list[Mesh], path, scale: float = 1.0) -> None:
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    lines, mats, off = [f"mtllib {mtl.name}"], {}, 1
    for m in meshes:
        mats.setdefault(m.material, color_of(m.material))
        lines += [f"o {m.name.replace(' ', '_')}", f"usemtl {m.material}"]
        lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in _yup(m.verts, scale)]
        lines += [f"f {a + off} {b + off} {c + off}" for a, b, c in m.faces]
        off += len(m.verts)
    path.write_text("\n".join(lines) + "\n")
    mtl.write_text("".join(f"newmtl {n}\nKd {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\nd {0.35 if n == 'glass' else 1.0}\n\n"
                           for n, c in mats.items()))


def _pad(b: bytes, fill: bytes) -> bytes:
    return b + fill * ((-len(b)) % 4)


def to_glb(meshes: list[Mesh], path, scale: float = 1.0) -> None:
    """Minimal glTF 2.0 binary: one node + mesh + PBR material per Mesh."""
    blob, views, accessors, gmeshes, nodes, materials, mat_index = b"", [], [], [], [], [], {}
    for m in meshes:
        pos = _yup(m.verts, scale).astype("<f4")
        idx = m.faces.astype("<u4").reshape(-1)
        for data, target in ((pos.tobytes(), 34962), (idx.tobytes(), 34963)):
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
            blob += _pad(data, b"\x00")
        pa, ia = len(accessors), len(accessors) + 1
        accessors.append({"bufferView": len(views) - 2, "componentType": 5126, "count": len(pos), "type": "VEC3",
                          "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        if m.material not in mat_index:
            r, g, b = color_of(m.material)
            glass = m.material == "glass"
            materials.append({"name": m.material, "alphaMode": "BLEND" if glass else "OPAQUE", "doubleSided": True,
                              "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, 0.35 if glass else 1.0],
                                                       "metallicFactor": 0.0, "roughnessFactor": 0.8}})
            mat_index[m.material] = len(materials) - 1
        gmeshes.append({"name": m.name, "primitives": [{"attributes": {"POSITION": pa}, "indices": ia,
                                                        "material": mat_index[m.material]}]})
        nodes.append({"name": m.name, "mesh": len(gmeshes) - 1})
    doc = {"asset": {"version": "2.0", "generator": "setd"}, "scene": 0,
           "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": gmeshes,
           "materials": materials, "accessors": accessors, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}]}
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(blob)
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                           + struct.pack("<II", len(blob), 0x004E4942) + blob)


def blender_script(meshes: list[Mesh], cameras, path, scale: float = 1.0) -> None:
    """Write a Python file; in Blender: Scripting tab > Open > Run Script."""
    data = [{"name": m.name, "material": m.material, "color": list(color_of(m.material)),
             "verts": (m.verts * scale).round(5).tolist(), "faces": m.faces.tolist()} for m in meshes]
    cams = [{"name": c.name, "pos": [v * scale for v in c.pos], "target": [v * scale for v in c.target],
             "lens": c.lens_mm, "sensor": c.sensor_w} for c in cameras]
    code = f'''import bpy
from mathutils import Vector

MESHES = {json.dumps(data)}
CAMERAS = {json.dumps(cams)}

mats = {{}}
for m in MESHES:
    me = bpy.data.meshes.new(m["name"])
    me.from_pydata([tuple(v) for v in m["verts"]], [], [tuple(f) for f in m["faces"]])
    me.update()
    ob = bpy.data.objects.new(m["name"], me)
    bpy.context.collection.objects.link(ob)
    if m["material"] not in mats:
        mat = bpy.data.materials.new(m["material"])
        mat.diffuse_color = (*m["color"], 1.0)
        mats[m["material"]] = mat
    me.materials.append(mats[m["material"]])

for c in CAMERAS:
    cam = bpy.data.cameras.new(c["name"])
    cam.lens, cam.sensor_width = c["lens"], c["sensor"]
    ob = bpy.data.objects.new(c["name"], cam)
    bpy.context.collection.objects.link(ob)
    ob.location = Vector(c["pos"])
    ob.rotation_euler = (Vector(c["target"]) - Vector(c["pos"])).to_track_quat("-Z", "Y").to_euler()
'''
    Path(path).write_text(code)
