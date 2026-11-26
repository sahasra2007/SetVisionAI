"""CPU-only tests for sketch -> walkable 3D (no models, no browser). Run: python tests/test_walkable.py"""
import json
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from setd import viewer, walkable as W  # noqa: E402
from setd.sketch import prepare_conditioning  # noqa: E402


def _toy(h=240, w=320):
    yy, _ = np.mgrid[0:h, 0:w]
    depth = (yy / h * 0.4).astype(np.float32)
    img = np.full((h, w, 3), 200, np.uint8)
    a = np.zeros((h, w), bool); a[100:200, 60:140] = True
    b = np.zeros((h, w), bool); b[80:170, 200:280] = True
    depth[a], depth[b] = 0.9, 0.55
    img[a], img[b] = (180, 40, 40), (40, 40, 180)
    return Image.fromarray(img), depth, a, b


def test_distance_mapping():
    d = W.disparity_to_distance(np.array([0.0, 1.0]), near=2.0, far=10.0)
    assert abs(d[0] - 10.0) < 1e-4 and abs(d[1] - 2.0) < 1e-4


def test_select_masks_keeps_whole_objects():
    img, depth, a, b = _toy()
    part = a.copy(); part[:, 100:] = False                       # a part of object a
    wall = np.ones_like(a)                                         # huge: stays background
    out = W.select_masks([part, a, b, wall])
    assert len(out) == 2 and not (out[0] & out[1]).any()
    assert max(int(m.sum()) for m in out) >= int(a.sum()) * 0.9


def test_depth_band_fallback_finds_blobs():
    img, depth, a, b = _toy()
    assert len(W.segment_by_depth(depth)) >= 2


def test_scene_is_layered_and_solid():
    img, depth, a, b = _toy()
    sc = W.build_scene(img, depth, [a, b], ["sofa", "chair"], step=4)
    assert [n.name for n in sc.nodes] == ["background", "01_sofa", "02_chair"]
    front, hidden = sc.nodes[1].prims
    assert hidden.pos[:, 2].min() < front.pos[:, 2].min()          # the back sits behind the front
    assert hidden.tint < 1.0
    assert sc.nodes[1].info["distance"] < sc.nodes[2].info["distance"]   # sofa is nearer than the chair (depth 0.9 vs 0.55)


def test_noisy_depth_does_not_shred_the_mesh():
    """Real depth maps of detailed renders are noisy; the old per-vertex test dropped most faces (looked pixelated)."""
    rng = np.random.default_rng(1)
    h, w = 384, 512
    yy, _ = np.mgrid[0:h, 0:w]
    depth = (0.1 + 0.6 * yy / h + rng.normal(0, 0.04, (h, w))).clip(0, 1).astype(np.float32)
    img = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    sc = W.build_scene(img, depth, [], step=4)
    total_quads = ((h + 3) // 4 - 1) * ((w + 3) // 4 - 1) * 2
    assert len(sc.nodes[0].prims[0].idx) > 0.85 * total_quads      # idx is (triangles, 3)


def test_depth_coherence_rejects_floor_like_masks():
    h, w = 200, 300
    _, xx = np.mgrid[0:h, 0:w]
    depth = (xx / w).astype(np.float32)                    # distance changes a lot across x
    floor = np.zeros((h, w), bool); floor[60:140, 20:280] = True
    obj = np.zeros((h, w), bool); obj[60:140, 20:60] = True
    depth[obj] = 0.5
    assert len(W.select_masks([floor], depth=depth)) == 0
    assert len(W.select_masks([obj], depth=depth)) == 1


def test_glb_roundtrip_and_viewer():
    img, depth, a, b = _toy()
    sc = W.build_scene(img, depth, [a, b], ["sofa", "chair"], step=6)
    with tempfile.TemporaryDirectory() as d:
        glb = os.path.join(d, "s.glb")
        info = W.scene_to_glb(sc, glb)
        raw = open(glb, "rb").read()
        magic, ver, total = struct.unpack("<III", raw[:12])
        assert magic == 0x46546C67 and ver == 2 and total == len(raw)
        n, _ = struct.unpack("<II", raw[12:20])
        doc = json.loads(raw[20:20 + n])
        assert [x["name"] for x in doc["nodes"]] == list(info)
        # every triangle must be drawn: the index accessor must count ALL indices (this bug once showed 1/3 of the mesh)
        for mesh in doc["meshes"]:
            for pr, node in zip(mesh["primitives"], next(n for n in sc.nodes if n.name == mesh["name"]).prims):
                assert doc["accessors"][pr["indices"]]["count"] == 3 * len(node.idx)
        page = viewer.viewer_html(glb, info, 65, sc.aspect)
        assert "01_sofa" in page and "GLTFLoader" in page
        if subprocess.run(["which", "node"], capture_output=True).returncode == 0:   # syntax-check the viewer script
            import re
            js = re.search(r'<script type="module">(.*?)</script>', page, re.S).group(1)
            p = os.path.join(d, "v.mjs")
            open(p, "w").write(js)
            assert subprocess.run(["node", "--check", p], capture_output=True).returncode == 0


def test_pencil_scan_is_cleaned():
    rng = np.random.default_rng(0)
    h, w = 300, 400
    paper = 215 + rng.normal(0, 4, (h, w)) + np.linspace(0, 25, w)[None, :]   # grainy paper, uneven light
    paper[100:103, 40:360] -= 70                                              # one faint pencil stroke
    cond = np.array(prepare_conditioning(Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8)).convert("RGB"), max_side=400).convert("L"))
    assert (cond[96:112, 40:360] > 0).any()                                    # stroke kept
    assert (cond > 0).mean() < 0.05                                            # paper grain not turned into lines



def test_sketch_vs_photo_detection():
    """A photo must NOT be re-rendered as a sketch (that made every input come out as the same room)."""
    from setd import photo_match as P
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:240, 0:320]
    photo = np.stack([120 + 80 * np.sin(xx / 37.), 100 + 90 * np.cos(yy / 29.), 90 + 60 * np.sin((xx + yy) / 50.)], -1)
    photo = np.clip(photo + rng.normal(0, 6, photo.shape), 0, 255).astype(np.uint8)
    paper = np.full((240, 320), 240, np.uint8); paper[100:103, 40:280] = 30; paper[:, 150:153] = 40
    assert not P.looks_like_sketch(Image.fromarray(photo))
    assert P.looks_like_sketch(Image.fromarray(paper).convert("RGB"))


def test_scene_text_drops_the_default_and_uses_the_picture():
    from setd import photo_match as P
    assert P.scene_text("detective office", "kitchen, a table by a window") == "kitchen, a table by a window"
    assert P.scene_text("cosy cabin", "bedroom") == "cosy cabin, bedroom"
    assert P.scene_text("detective office", "") == "interior room"


def test_sharpen_and_refine_keep_geometry_and_raise_resolution():
    from setd import photo_match as P
    img, depth, a, b = _toy()
    tex = P.sharpen_texture(img, target=640, use_model=False)
    assert max(tex.size) == 640 and abs(tex.width / tex.height - img.width / img.height) < 0.02
    d = P.refine_depth(img, depth)
    assert d.shape == (img.height, img.width) and 0.0 <= d.min() and d.max() <= 1.0
    assert d[a].mean() > d[~a & ~b].mean()                              # the near object stays nearer than the wall
    sc = W.build_scene(img, d, [a, b], ["sofa", "chair"], step=4, tex=tex)
    assert sc.images[1].size == tex.size and sc.images[0].size == tex.size   # sharp colours, geometry unchanged
    p = os.path.join(tempfile.mkdtemp(), "t.glb")
    W.scene_to_glb(sc, p)
    blob = open(p, "rb").read()
    n = struct.unpack("<I", blob[12:16])[0]
    doc = json.loads(blob[20:20 + n])
    assert doc["images"][0]["mimeType"] == "image/jpeg" and doc["samplers"][0]["minFilter"] == 9987


def test_room_follows_the_picture():
    """Section A used to show the same room for every render. The room must now come from the picture."""
    from setd import budget, geometry3d, room_from_image as R, safety
    from setd.camera import Camera, rasterize
    img, depth, a, b = _toy()                                         # red sofa near on the left, blue chair farther on the right
    lay = R.layout_from_image(img, depth, [a, b], ["sofa", "chair"])
    sofa, chair = lay.objects
    assert sofa.kind == "sofa" and chair.kind == "chair"
    assert sofa.x < chair.x and sofa.y < chair.y                       # left stays left, nearer stays nearer
    assert sofa.material != chair.material and sofa.material.startswith("rgb_")   # colours come from the picture
    assert geometry3d.color_of(sofa.material)[0] > geometry3d.color_of(sofa.material)[2]   # the red sofa is reddish
    # a different picture gives a different room
    flipped = Image.fromarray(np.array(img)[:, ::-1].copy())
    lay2 = R.layout_from_image(flipped, depth[:, ::-1].copy(), [a[:, ::-1].copy(), b[:, ::-1].copy()], ["sofa", "chair"])
    assert lay2.objects[0].x > lay2.objects[1].x
    far_depth = (depth * 0.5).astype(np.float32)                        # everything farther away -> a deeper room
    assert R.layout_from_image(img, far_depth, [a, b], ["sofa", "chair"]).depth >= lay.depth
    # windows and doors become openings; the rest of the app can use the result
    win = np.zeros_like(a); win[40:90, 140:200] = True
    lay3 = R.layout_from_image(img, depth, [a, b, win], ["sofa", "chair", "window"])
    assert [o.kind for o in lay3.openings] == ["window"] and len(lay3.objects) == 2
    assert budget.estimate(lay3) and safety.check(lay3, [Camera.from_dict(c) for c in lay3.cameras])
    assert rasterize(geometry3d.build_meshes(lay3), Camera.from_dict(lay3.cameras[0]), (160, 120)).shaded().shape[:2] == (120, 160)
    assert type(lay3).from_dict(lay3.to_dict()).objects[0].material == sofa.material   # survives the layout text box


def test_floor_contact_sets_distance():
    """Objects are placed front to back from where they touch the floor (eye height 1.45 m), not from a guessed depth range."""
    from setd import room_from_image as R
    w, h = 640, 480
    img = Image.fromarray(np.full((h, w, 3), 120, np.uint8))
    depth = np.tile(np.linspace(1, 0, h, dtype=np.float32)[:, None], (1, w))           # relative depth: near at the bottom
    f = (w / 2) / np.tan(np.radians(65) / 2)
    def box_at(dist):                                                                  # a 0.6 m box whose base is `dist` m away
        v1 = int(h / 2 + R.CAM_H * f / dist)
        m = np.zeros((h, w), bool); m[v1 - 60:v1, 100:200] = True
        return m
    near_m, far_m = box_at(3.5), box_at(6.0)
    lay = R.layout_from_image(img, depth, [near_m, far_m], ["crate", "crate"])
    a, b = lay.objects
    assert 3.2 < a.y - R.CAM_Y - a.d / 2 < 3.8 and 5.6 < b.y - R.CAM_Y - b.d / 2 < 6.4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
