"""Tests for the planning features (no torch needed): python tests/test_features.py"""
import json
import struct
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd import budget, continuity, dressing, export, safety  # noqa: E402
from setd.camera import Camera, camera_path, frame_distance, orbit_cameras, project, rasterize, standard_shots, visibility, walkthrough_cameras  # noqa: E402
from setd.depth3d import relief_glb, relief_obj  # noqa: E402
from setd.geometry3d import build_meshes, wall_segments  # noqa: E402
from setd.layout import Layout, Obj, Opening, Person  # noqa: E402
from setd.learning import PreferenceModel  # noqa: E402
from setd.llm import parse_json_block, sanitize_changes  # noqa: E402
from setd.texturing import textured_room_glb  # noqa: E402
from setd.presets import RenderSpec  # noqa: E402
from setd.video import parallax_frames, write_video  # noqa: E402

DOOR = Opening("door", "south", 1.0, 0.9, 2.1)


def room(objs=(), people=(Person("a", 3, 1.6),), **kw):
    return Layout(6, 4.5, 3, openings=[DOOR, Opening("window", "north", 2, 1.5, 1.2, 1.0)],
                  objects=list(objs), people=list(people), **kw)


def codes(findings):
    return {f.code for f in findings}


# ---- layout & geometry
def test_layout_roundtrip_and_rotated_aabb():
    L = room([Obj("desk", "desk", 3, 3, 2, 1, 0.75, rot=90)])
    with tempfile.TemporaryDirectory() as d:
        L.save(Path(d) / "l.json")
        L2 = Layout.load(Path(d) / "l.json")
    assert L2.objects[0].name == "desk" and len(L2.openings) == 2
    x0, y0, _, x1, y1, _ = L.objects[0].aabb()
    assert abs((x1 - x0) - 1) < 1e-9 and abs((y1 - y0) - 2) < 1e-9  # rotated 90: w and d swap


def test_wall_segments_with_door_and_window():
    segs = wall_segments(6, 3, [(1, 0.9, 0, 2.1)])
    assert (0, 1, 0, 3) in segs and (1, 1.9, 2.1, 3) in segs and (1.9, 6, 0, 3) in segs
    win = wall_segments(6, 3, [(2, 1.5, 1.0, 2.2)])
    assert len(win) == 4  # left, sill, lintel, right


def test_bad_layout_rejected():
    try:
        Layout.from_dict({"width": 5, "depth": 4, "openings": [{"wall": "up"}]})
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---- cameras & rasteriser
def test_frame_distance_and_projection():
    assert abs(frame_distance(1.5, 35, 0.6, 24) - 3.646) < 0.01
    cam = Camera("c", (0, 0, 1.5), (0, 5, 1.5), 35)
    u, v, z = project([[0, 5, 1.5]], cam, (768, 512))
    assert abs(u[0] - 384) < 1e-6 and abs(v[0] - 256) < 1e-6 and abs(z[0] - 5) < 1e-6


def test_rasterize_lines_and_depth():
    L = room([Obj("desk", "desk", 3, 3, 1.6, 0.8, 0.75)])
    v = rasterize(build_meshes(L), Camera("c", (0.4, 0.4, 1.5), (3, 3, 1.0), 24), (192, 128))
    assert np.isfinite(v.depth).all()                      # closed room: every pixel hit something
    assert 0.02 < (v.lines()[:, :, 0] > 0).mean() < 0.3
    d = v.depth_image()
    assert d.max() > 200 and d.min() > 0


def test_standard_shots_are_usable():
    L = room([Obj("desk", "desk", 3, 3.3, 1.7, 0.8, 0.75)])
    cams = standard_shots(L, "desk")
    assert [c.name for c in cams] == ["wide_sw", "wide_ne", "medium", "close", "top"]
    for c in cams[:4]:
        assert 0 < c.pos[0] < 6 and 0 < c.pos[1] < 4.5
    assert cams[4].no_ceiling and cams[4].pos[2] > 3


def test_visibility_blocked_by_prop():
    p = Person("a", 3, 3, 1.8)
    L = room([Obj("wall", "cabinet", 3, 2, 3, 0.3, 2.0)], people=[p])
    assert visibility(Camera("c", (3, 0.5, 1.5), (3, 3, 1.5)), L, p) == 0.0
    assert visibility(Camera("c", (1, 3, 1.5), (3, 3, 1.5)), room(people=[p]), p) == 1.0


def test_camera_path_hits_waypoints():
    a, b, c = Camera("a", (0, 0, 1.5), (1, 1, 1)), Camera("b", (2, 1, 1.5), (3, 2, 1), 50), Camera("c", (4, 3, 1.5), (5, 4, 1))
    path = camera_path([a, b, c], 21)
    assert len(path) == 21 and np.allclose(path[0].pos, a.pos) and np.allclose(path[-1].pos, c.pos)
    assert np.allclose(path[10].pos, b.pos, atol=1e-6) and abs(path[10].lens_mm - 50) < 1e-6


# ---- export
def test_glb_and_obj_valid():
    meshes = build_meshes(room([Obj("desk", "desk", 3, 3, 1.6, 0.8, 0.75)]))
    with tempfile.TemporaryDirectory() as d:
        glb, obj = Path(d) / "s.glb", Path(d) / "s.obj"
        export.to_glb(meshes, glb)
        export.to_obj(meshes, obj)
        raw = glb.read_bytes()
        magic, ver, total = struct.unpack("<III", raw[:12])
        assert magic == 0x46546C67 and ver == 2 and total == len(raw)
        jlen, jtype = struct.unpack("<II", raw[12:20])
        doc = json.loads(raw[20:20 + jlen])
        blen, _ = struct.unpack("<II", raw[20 + jlen:28 + jlen])
        assert doc["buffers"][0]["byteLength"] == blen and len(doc["nodes"]) == len(meshes)
        for v in doc["bufferViews"]:
            assert v["byteOffset"] + v["byteLength"] <= blen
        text = obj.read_text()
        assert text.count("\nv ") + 1 >= sum(len(m.verts) for m in meshes) and (Path(d) / "s.mtl").exists()
        export.blender_script(meshes, standard_shots(room()), Path(d) / "b.py")
        compile((Path(d) / "b.py").read_text(), "b.py", "exec")  # valid Python


# ---- safety
def test_safety_clean_and_problem_layouts():
    assert safety.check(room([Obj("desk", "desk", 3, 3.2, 1.6, 0.8, 0.75)])) == []
    assert "door_blocked" in codes(safety.check(room([Obj("crate", "crate", 1.45, 0.4, 0.8, 0.6, 0.6)])))
    assert "unreachable" in codes(safety.check(room([Obj("w", "cabinet", 3, 1.8, 6.0, 0.4, 1.5)], people=[Person("a", 3, 3.5)])))
    tight = room([Obj("a", "cabinet", 1.5, 2.0, 3.0, 0.5, 1.5), Obj("b", "cabinet", 5.0, 2.0, 2.0, 0.5, 1.5)], people=[Person("a", 3, 3.5)])
    assert codes(safety.check(tight)) == {"tight_passage"}
    assert "person_in_prop" in codes(safety.check(room([Obj("desk", "desk", 3, 3, 1.6, 0.8, 0.75)], people=[Person("a", 3, 3)])))
    assert "out_of_bounds" in codes(safety.check(room([Obj("x", "table", 5.9, 2, 1.0, 1.0, 0.7)])))
    assert "overlap" in codes(safety.check(room([Obj("a", "table", 3, 3, 1, 1, 0.7), Obj("b", "table", 3.3, 3, 1, 1, 0.7)])))


def test_camera_crew_checks():
    L = room([Obj("desk", "desk", 1.6, 1.4, 1.0, 0.6, 0.75)])
    f = safety.check(L, [Camera("c", (1.0, 1.0, 1.5), (3, 3, 1))])
    assert "crew_space" in codes(f)
    assert "camera_in_prop" in codes(safety.check(L, [Camera("c", (1.6, 1.4, 0.5), (3, 3, 1))]))
    assert "camera_outside" in codes(safety.check(L, [Camera("c", (-2, 2, 1.5), (3, 3, 1))]))


# ---- budget
def test_budget_sums_and_overrides():
    L = room([Obj("sofa", "sofa", 3, 3, 2, 1, 0.8, acquire="rent"), Obj("special", "generic", 4, 3, 1, 1, 1, cost=1000)])
    e = budget.estimate(L)
    assert abs(sum(l["total"] for l in e["lines"]) - e["subtotal"]) < 0.05
    assert abs(e["total"] - (e["subtotal"] + e["labor"] + e["contingency"])) < 0.05
    assert any(l["item"].startswith("special") and l["total"] == 1000 for l in e["lines"])
    assert any(l["item"].startswith("sofa") and l["total"] == 90 for l in e["lines"])  # rent price
    assert "Total" in budget.to_markdown(e)


# ---- dressing
def test_dressing_suggest_and_place():
    L = room([Obj("desk", "desk", 3, 3.3, 1.7, 0.8, 0.75)], room_type="office", style="noir_1940s")
    sugs = dressing.suggest(L, n=5)
    assert sugs and all(s.prop.kind != "desk" for s in sugs)
    assert all(s.prop.name != "banker's desk lamp" or any(o.kind == "desk" for o in L.objects) for s in sugs)
    before = len(check_errors(L))
    placed = 0
    for s in sugs:
        placed += dressing.apply(L, s) is not None
    assert placed >= 3 and len(check_errors(L)) == before == 0
    assert dressing.suggest(L, n=5, rejected={s.prop.name for s in sugs})[0].prop.name not in {s.prop.name for s in sugs}


def check_errors(L):
    return [f for f in safety.check(L) if f.level == "error" or f.code == "overlap"]


# ---- continuity
def test_continuity_renders_specs_layouts():
    red, blue = Image.new("RGB", (64, 64), (200, 40, 40)), Image.new("RGB", (64, 64), (40, 40, 200))
    same = continuity.compare_renders(red, red.copy())
    diff = continuity.compare_renders(red, blue)
    assert same["palette_delta_e"] < 1 and not same["findings"]
    assert diff["palette_delta_e"] > 30 and "palette_shift" in codes(diff["findings"])
    a, b = RenderSpec(scene="x", style="noir_1940s", time="day"), RenderSpec(scene="x", style="art_deco", time="night")
    assert codes(continuity.compare_specs(a, b)) == {"style_changed", "time_changed"}
    L1 = room([Obj("lamp", "lamp", 1, 1, 0.3, 0.3, 1.0), Obj("desk", "desk", 3, 3, 1.6, 0.8, 0.75)])
    L2 = room([Obj("lamp", "lamp", 2, 1, 0.3, 0.3, 1.0), Obj("chair", "chair", 3, 2, 0.5, 0.5, 0.9)])
    f = continuity.compare_layouts(L1, L2)
    assert {"prop_moved", "prop_removed", "prop_added"} <= codes(f)
    assert "prop_moved" not in codes(continuity.compare_layouts(L1, L2, allow={"lamp"}))
    rep = continuity.continuity_report([{"name": "s1", "layout": L1, "spec": a}, {"name": "s2", "layout": L2, "spec": b}])
    assert rep and rep[0].level in ("warning", "error")


# ---- learning from feedback
def test_preference_model_learns_and_handles_empty():
    def rec(style, status, cs=1.0):
        return {"status": status, "params": {"spec": {"style": style, "mood": None, "time": "night", "weather": None}, "model": "scribble", "control_scale": cs}}
    recs = [rec("noir_1940s", "approved")] * 6 + [rec("brutalist", "rejected")] * 6 + [rec("art_deco", "draft")]
    m = PreferenceModel().fit(recs)
    assert m.n == 12 and m.rate("style", "noir_1940s")[0] > 0.7 and m.rate("style", "brutalist")[0] < 0.3
    top = m.recommend(RenderSpec(scene="x"), top=1, lock=("mood", "weather", "time"))
    assert top[0][0].style == "noir_1940s"
    empty = PreferenceModel().fit([])
    assert empty.recommend(RenderSpec(scene="x"), top=2)  # still returns candidates


# ---- video / depth / llm helpers
def test_video_parallax_and_relief():
    img = Image.fromarray((np.random.default_rng(0).random((64, 96, 3)) * 255).astype(np.uint8))
    depth = np.tile(np.linspace(0, 1, 96, dtype=np.float32), (64, 1))
    for mode in ("orbit", "dolly"):
        fr = parallax_frames(img, depth, n=8, mode=mode, amount=0.05)
        assert len(fr) == 8 and fr[0].shape == (64, 96, 3) and not np.array_equal(fr[0], fr[4])
    with tempfile.TemporaryDirectory() as d:
        write_video(fr, Path(d) / "v.mp4", fps=8)
        assert (Path(d) / "v.mp4").stat().st_size > 500
        relief_obj(img, depth, Path(d) / "r.obj", step=8)
        assert (Path(d) / "r.obj").read_text().count("\nf ") > 10 and (Path(d) / "r.png").exists()


def test_orbit_walkthrough_and_relief_glb():
    L = room([Obj("desk", "desk", 3, 3.2, 1.6, 0.8, 0.75)])
    orb = orbit_cameras(L, 12)
    assert len(orb) == 12 and all(c.no_ceiling and c.pos[2] > L.height for c in orb)
    assert not (0 < orb[0].pos[0] < L.width and 0 < orb[0].pos[1] < L.depth)  # circles outside the room
    wp = walkthrough_cameras(L)
    assert len(wp) == 3 and 0 < wp[0].pos[0] < L.width
    view = rasterize(build_meshes(L, ceiling=False), orb[0], (160, 120))
    assert (~np.isfinite(view.depth)).any() and np.isfinite(view.depth).any()  # room in front of empty background
    img = Image.fromarray((np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8))
    depth = np.tile(np.linspace(0, 1, 80, dtype=np.float32), (60, 1))
    with tempfile.TemporaryDirectory() as d:
        relief_glb(img, depth, Path(d) / "r.glb", step=4)
        raw = (Path(d) / "r.glb").read_bytes()
    magic, ver, total = struct.unpack("<III", raw[:12])
    jlen = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + jlen])
    blen = struct.unpack("<I", raw[20 + jlen:24 + jlen])[0]
    assert magic == 0x46546C67 and total == len(raw) and doc["buffers"][0]["byteLength"] == blen
    assert doc["accessors"][0]["count"] == doc["accessors"][1]["count"]            # one UV per vertex
    assert all(v["byteOffset"] + v["byteLength"] <= blen for v in doc["bufferViews"])
    assert doc["images"][0]["mimeType"] == "image/png" and doc["accessors"][2]["count"] % 3 == 0


def test_textured_room_and_details():
    L = room([Obj("chair", "chair", 3, 3, 0.5, 0.5, 0.9), Obj("shelf", "shelf", 1.0, 0.25, 1.2, 0.4, 1.9)])
    plain = Layout.from_dict({**L.to_dict(), "details": False})
    assert len(build_meshes(L)) > len(build_meshes(plain)) + 20        # legs, boards, frames, baseboards...
    cam = standard_shots(L)[0]
    img = Image.fromarray(rasterize(build_meshes(L), cam, (256, 171)).shaded())
    with tempfile.TemporaryDirectory() as d:
        frac = textured_room_glb(L, cam, img, Path(d) / "t.glb")
        raw = (Path(d) / "t.glb").read_bytes()
    assert 0.1 < frac < 0.9
    magic, ver, total = struct.unpack("<III", raw[:12])
    jlen = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + jlen])
    blen = struct.unpack("<I", raw[20 + jlen:24 + jlen])[0]
    assert magic == 0x46546C67 and total == len(raw) and len(doc["meshes"][0]["primitives"]) == 2
    uv = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]]
    assert uv["count"] == doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"]
    blob = raw[28 + jlen:]
    view = doc["bufferViews"][uv["bufferView"]]
    uvs = np.frombuffer(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]], dtype="<f4")
    assert uvs.min() >= 0 and uvs.max() <= 1                             # every painted vertex maps inside the picture
    assert all(v["byteOffset"] + v["byteLength"] <= blen for v in doc["bufferViews"])


def test_llm_helpers_offline():
    assert parse_json_block('Sure!\n```json\n{"mood": "eerie", "extra": "fog"}\n```') == {"mood": "eerie", "extra": "fog"}
    assert sanitize_changes({"mood": "eerie", "style": "nonsense", "time": "night", "bogus": 1, "extra": "x" * 500}) == \
        {"mood": "eerie", "time": "night", "extra": "x" * 200}


def test_history_concurrent_writes():
    from concurrent.futures import ThreadPoolExecutor

    from setd.history import VersionStore
    with tempfile.TemporaryDirectory() as d:
        s = VersionStore(d)
        im = Image.new("RGB", (8, 8))
        ids = [s.add(im, im, {"i": i}) for i in range(6)]
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda v: s.comment(v, "t", "hi"), ids))
        assert all(len(r["comments"]) == 1 for r in s.list())


def test_example_layout_is_clean():
    L = Layout.load(Path(__file__).resolve().parents[1] / "examples" / "detective_office.json")
    assert not [f for f in safety.check(L, standard_shots(L)) if f.level == "error"]


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
