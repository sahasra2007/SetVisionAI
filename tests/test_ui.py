"""UI wiring tests with a FAKE gradio (no gradio/torch needed): every event handler is called with realistic
inputs and must return as many values as it has output components. Real Gradio is not exercised here."""
import inspect
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EVENTS = []
TABS = []


class GrError(Exception):
    pass


class Select:
    def __init__(self, index=0, value=None):
        self.index, self.value = index, value


class Comp:
    def __init__(self, *a, **k):
        self.a, self.k = a, k
        if type(self).__name__ == "Tab":
            TABS.append(a[0] if a else k.get("label", ""))

    def __enter__(self):
        return self

    def __exit__(self, *e):
        return False

    def _reg(self, kind, fn=None, inputs=None, outputs=None, **kw):
        EVENTS.append((kind, fn, inputs, outputs))
        return self

    def click(self, *a, **k): return self._reg("click", *a, **k)
    def change(self, *a, **k): return self._reg("change", *a, **k)
    def select(self, *a, **k): return self._reg("select", *a, **k)
    def then(self, *a, **k): return self._reg("then", *a, **k)
    def load(self, *a, **k): return self  # js-only page-load hook: nothing to call
    def queue(self, *a, **k): return self
    def launch(self, *a, **k): return self


class FakeGradio(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (Comp,), {})
        setattr(self, name, cls)
        return cls


fake = FakeGradio("gradio")
fake.Error, fake.SelectData = GrError, Select
fake.update = lambda **k: {"update": k}
fake.Progress = lambda **k: None
fake.themes = types.SimpleNamespace(Soft=lambda **k: None)
sys.modules["gradio"] = fake

from setd import ui  # noqa: E402
from setd.sketch import prepare_conditioning  # noqa: E402


class FakeRenderer:
    def render(self, sketch, spec, n=1, seed=0, steps=25, guidance=7.5, control_scale=1.0, max_side=768):
        cond = prepare_conditioning(sketch, max_side=max_side)
        return [Image.new("RGB", cond.size, (60 * i % 255, 110, 130)) for i in range(n)], cond


    def render_cond(self, cond, spec, n=1, seed=0, steps=25, guidance=7.5, control_scale=1.0, reference=None):
        return [Image.new("RGB", cond.size, (200, 90 + i, 40)) for i in range(n)]


class FakeEditor:
    def mask_from_box(self, size, box):
        return _box(size, box)

    def edit(self, image, mask, prompt, **kw):
        return image.copy()


def _box(size, box):
    m = np.zeros((size[1], size[0]), np.uint8)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = 255
    return m


def sketch_img():
    im = Image.new("RGB", (576, 384), "white")
    from PIL import ImageDraw
    ImageDraw.Draw(im).rectangle([100, 120, 400, 300], outline="black", width=4)
    return im


def default_for(c):
    n, a, k = type(c).__name__, c.a, c.k
    if n == "State":
        return a[0] if a else k.get("value")
    if n in ("Image", "Sketchpad"):
        return sketch_img()
    if n == "Gallery":
        return []
    if n in ("Dropdown", "Radio"):
        ch = a[0] if a else k.get("choices", [])
        return k.get("value") if k.get("value") is not None else (ch[0] if ch else None)
    if n == "Slider":
        return a[2] if len(a) > 2 else k.get("value")
    if n == "Number":
        return a[0] if a else k.get("value", 0)
    if n == "Textbox":
        return k.get("value", "")
    return k.get("value")


def event_args(fn, inputs):
    comps = inputs if isinstance(inputs, list) else ([] if inputs is None else [inputs])
    args = [default_for(c) for c in comps]
    params = list(inspect.signature(fn).parameters.values())
    wants_evt = any("SelectData" in str(p.annotation) for p in params)
    return args, wants_evt


def n_outputs(outputs):
    return 0 if outputs is None else (len(outputs) if isinstance(outputs, list) else 1)


def call(name, *override, evt=None):
    fn, inputs, outputs = next((f, i, o) for _, f, i, o in EVENTS if f.__name__ == name)
    args, wants_evt = event_args(fn, inputs)
    if override:
        args = list(override)
    if wants_evt:
        args.append(evt or Select(0))
    res = fn(*args)
    k = n_outputs(outputs)
    if k > 1:
        assert isinstance(res, (tuple, list)) and len(res) == k, f"{name}: returned {type(res).__name__} of len {len(res) if hasattr(res, '__len__') else '?'}, expected {k}"
    elif k == 1:
        assert not isinstance(res, tuple), f"{name}: single output must not be a tuple"
    return res


def build():
    EVENTS.clear()
    TABS.clear()
    d = tempfile.mkdtemp()
    ui.build_ui(store_dir=d, renderer_factory=lambda m: FakeRenderer(), editor_factory=lambda: FakeEditor(),
                depth_estimator=lambda img: np.tile(np.linspace(0, 1, img.width, dtype=np.float32), (img.height, 1)))
    return d


def test_every_handler_has_matching_outputs():
    build()
    names = sorted({f.__name__ for _, f, _, _ in EVENTS})
    ok_errors = 0
    for name in names:
        try:
            _, inputs, _ = next((e for e in EVENTS if e[1].__name__ == name))[1:]
            evt = Select([10, 10]) if name == "add_point" else Select(0)
            call(name, evt=evt)
        except GrError:
            ok_errors += 1  # a friendly "do X first" message is a valid result for empty dummy inputs
    assert len(names) >= 20, names
    print(f"   checked {len(names)} handlers ({ok_errors} raised friendly errors on empty input)")


def test_full_user_flow():
    build()
    # preset fills the fields; prompt preview reflects them
    sc, st, mo, ti, we = call("apply_preset", "Noir office")
    assert st == "noir_1940s" and ti == "night"
    pv = call("prompt_preview", sc, "", st, mo, ti, we, "")
    assert "film noir" in pv and "rain" in pv
    # no sketch -> friendly message, not a crash
    gal, cond, ids, status = call("do_render", None, sc, "", st, mo, ti, we, "", 2, 0, 1.0, 20, 7.5, "scribble", 512, None)
    assert gal == [] and "sketch" in status.lower()
    # render with a sketch
    gal, cond, ids, status = call("do_render", sketch_img(), sc, "", st, mo, ti, we, "", 2, 0, 1.0, 20, 7.5, "scribble", 512, None)
    assert len(gal) == 2 and len(ids) == 2 and "Done" in status
    # pick, approve
    sel, info = call("on_pick", ids, evt=Select(1))
    assert sel == ids[1]
    assert "approved" in call("quick_review", sel, "approved")
    # history
    items, hids = call("refresh_history", "approved")
    assert len(items) == 1 and hids == [ids[1]]
    _, hinfo = call("hist_pick", hids, evt=Select(0))
    assert ids[1] in hinfo
    assert "looks good" in call("hist_act", hids[0], "(keep)", "Dana", "looks good")
    # send to edit + box edit
    img, upd = call("send_to_edit", sel)
    assert isinstance(img, Image.Image) and upd["update"]["selected"] == "edit"
    pts, marked, _ = call("add_point", img, [], evt=Select([20, 20]))
    pts, marked, _ = call("add_point", img, pts, evt=Select([120, 90]))
    out, msg = call("do_edit", img, pts, "green wallpaper", "Box (two clicks)", sel)
    assert isinstance(out, Image.Image) and "Saved" in msg
    # learning
    rows, md, recs = call("learn_refresh", "detective office")
    assert rows and recs and "reviewed" in md
    assert call("apply_rec", recs)[0] == recs[0]["style"]


def test_director_flow():
    build()
    st0 = {}
    # assistant: updates the Render-tab dropdowns and the shared director state
    style, mood, time_, weather, light, angle, st, md = call("director_apply", "make it night and rainy, low angle, candlelight, add a chandelier", "victorian", "(none)", "(none)", "(none)", st0)
    assert (time_, weather, angle, light) == ("night", "rain", "low_angle", "candlelight") and "chandelier" in md
    assert st["lighting"] == "candlelight" and st["angle"] == "low_angle"
    # the prompt now carries them
    pv = call("prompt_preview", "parlor", "", style, mood, time_, weather, "", st)
    assert "candlelight" in pv and "low-angle" in pv
    # render uses them and the saved spec remembers them
    gal, cond, ids, status = call("do_render", sketch_img(), "parlor", "", style, mood, time_, weather, "", 1, 0, 1.0, 20, 7.5, "scribble", 512, None, st)
    assert len(ids) == 1 and "Done" in status
    # mood board saves 4 versions; compare two of them; sign-off
    out, msg = call("mood_board", sketch_img(), "parlor", "", "victorian", "(none)", "night", "rain", "", "Moods", 0, 1.0, 20, 7.5, "scribble", 512, st)
    assert len(out) == 4 and "History" in msg
    vids = [c.split("·")[-1].strip() for _, c in out]
    img, cmp_md = call("cmp_run", vids[0], vids[1])
    assert "Settings that differ" in cmp_md and "mood" in cmp_md
    assert "approved" in call("hist_signoff", vids[0], "Dana", "approved", "love it", 2) and "1 of 2" in call("hist_signoff", vids[0], "Dana", "approved", "", 2)
    # camera angles + sketch intelligence run without models (depth-band fallback)
    gal2, amsg = call("angles_run", "The selected render", sketch_img(), vids[0], ["Left 3/4", "Push in"])
    assert len(gal2) == 3
    st2, rep = call("intel_run", sketch_img(), "", "The sketch in the Render tab", True, st)
    assert isinstance(st2, dict)


def test_plan_flow():
    build()
    text = next(Path(ui.EXAMPLES, "layouts").glob("detective_office.json")).read_text()
    assert "detective" in call("load_layout", "detective_office")
    shots, safety_md, budget_md, files, glb = call("run_plan", text, "desk")
    assert len(shots) == 10 and "Safety check" in safety_md and "Total" in budget_md
    assert all(Path(f).exists() for f in files) and glb.endswith(".glb")
    new_text, msg = call("add_dressing", text, 3)
    assert "Added" in msg and len(new_text) > len(text) // 2
    sk, scene, style, upd, link = call("layout_to_sketch", text, "wide_sw")
    assert isinstance(sk, Image.Image) and upd["update"]["selected"] == "render" and link["camera"]["name"] == "wide_sw"
    # simple set editing (no JSON needed)
    t2, m2 = call("add_prop", text, "plant")
    assert "plant_1" in m2 and "plant_1" in t2
    t3, m3 = call("move_prop", t2, "plant_1", 0.25, 0)
    assert "Moved" in m3
    t4, m4 = call("remove_prop", t3, "plant_1")
    assert "plant_1" not in t4
    assert "plant_1" in call("prop_names", t2, None)["update"]["choices"]
    try:
        call("move_prop", t2, "", 0.25, 0)
    except GrError:
        pass
    else:
        raise AssertionError("moving with nothing selected should give a friendly error")
    try:
        call("run_plan", "{not json", "")
    except GrError as e:
        assert "Layout problem" in str(e)
    else:
        raise AssertionError("bad JSON should raise a friendly error")


def test_painted_room_flow():
    build()
    text = next(Path(ui.EXAMPLES, "layouts").glob("detective_office.json")).read_text()
    sk, scene, style, upd, link = call("layout_to_sketch", text, "wide_sw")
    gal, cond, ids, status = call("do_render", sk, scene, "", style, "(none)", "(none)", "(none)", "", 1, 0, 1.0, 20, 7.5, "scribble", 512, link)
    assert "Done" in status
    glb, msg = call("texture_room", ids[0])
    assert Path(glb).read_bytes()[:4] == b"glTF" and "painted" in msg
    # a render made from an unrelated (uploaded) sketch has no room to paint: friendly note, no crash
    gal, cond, ids2, _ = call("do_render", sketch_img(), scene, "", style, "(none)", "(none)", "(none)", "", 1, 0, 1.0, 20, 7.5, "scribble", 512, link)
    glb2, msg2 = call("texture_room", ids2[0])
    assert glb2 is None and "not made from a layout" in msg2
    try:
        call("texture_room", "")
    except GrError:
        pass
    else:
        raise AssertionError("needs a selected render")


def test_home_page():
    build()
    assert TABS[0].endswith("Home") and len(TABS) == 11, TABS
    from setd import home
    # every nav link / card jumps to a tab that exists
    labels = {t for _, t in home.MENU} | {f[2] for f in home.FEATURES}
    for lab in labels:
        assert any(lab in title for title in TABS), (lab, TABS)
    nav, hero, feats = home.navbar_html(), home.hero_html("data:image/jpeg;base64,AA", "data:image/jpeg;base64,BB"), home.features_html()
    assert "SetVisionAI" in nav and "SetVisionAI" in hero and "SetStudio" not in nav + hero
    assert "localStorage" in nav and "classList.toggle('dark')" in nav and "Create your design" in hero
    assert "type='range'" in hero and "Move to reveal" in hero and hero.count("class='scard'") == len(home.FEATURES) and "class='sframe'" in hero
    for html in (nav, hero, feats, home.footer_html()):
        assert html.count("<div") == html.count("</div>"), "unbalanced div tags"
    assert ".dark{" in home.CSS and "var(--s-bg)" in home.CSS and home.CSS.count("{") == home.CSS.count("}")
    s_uri, r_uri = home.hero_images(ui.EXAMPLES)
    assert s_uri.startswith("data:image/jpeg;base64,") and s_uri != r_uri
    out = call("home_example", evt=Select(1))
    assert len(out) == 7 and isinstance(out[0], Image.Image) and out[6]["update"]["selected"] == "render"


def test_examples_and_samples():
    build()
    assert len(ui._example_list()) == 8
    items = call("load_example", evt=Select(2))
    assert isinstance(items[0], Image.Image) and items[2] in ui.STYLES
    sk, scene, style = call("sample_sketch", "(none)")
    assert isinstance(sk, Image.Image) and style in ui.STYLES
    assert ui.to_pil({"composite": Image.new("RGBA", (8, 8), (0, 0, 0, 0))}).getpixel((0, 0)) == (255, 255, 255)


def test_threed_and_video_flow():
    import cv2
    build()
    text = next(Path(ui.EXAMPLES, "layouts").glob("detective_office.json")).read_text()
    glb = call("make_room_3d", text, True)
    raw = Path(glb).read_bytes()
    assert raw[:4] == b"glTF" and len(raw) > 1000
    for kind, quality, frames in (("Walk through the room", "Fast preview (blockout)", 6), ("Dollhouse orbit", "Fast preview (blockout)", 6),
                                  ("Walk through the room", "AI photoreal (slow, may flicker)", 4)):
        path, msg = call("make_room_video", text, kind, quality, frames, 8)
        assert path and Path(path).stat().st_size > 500 and "frames" in msg, msg
    cap = cv2.VideoCapture(path)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 3
    cap.release()
    # from a render
    img = sketch_img()
    model, msg = call("make_relief_3d", img)
    assert Path(model).read_bytes()[:4] == b"glTF" and "ready" in msg
    vid, msg = call("make_relief_video", img, "Dolly (push in)", 6, 0.03)
    assert Path(vid).stat().st_size > 500
    for fn, args in (("make_relief_3d", (None,)), ("make_relief_video", (None, "Orbit (sway side to side)", 6, 0.03))):
        try:
            call(fn, *args)
        except GrError:
            continue
        raise AssertionError(fn + " should ask for an image")



def test_walk_matches_the_input_picture():
    """A photo is used as it is; a sketch is rendered from ITS description, never from the untouched 'detective office'."""
    seen = []

    class Spy(FakeRenderer):
        def render(self, sketch, spec, **kw):
            seen.append((spec.prompt(), kw.get("max_side")))
            return super().render(sketch, spec, **kw)

    from setd import photo_match
    EVENTS.clear()
    ui.build_ui(store_dir=tempfile.mkdtemp(), renderer_factory=lambda m: Spy(), editor_factory=lambda: FakeEditor(),
                depth_estimator=lambda img: np.tile(np.linspace(0, 1, img.width, dtype=np.float32), (img.height, 1)))
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:300, 0:400]
    photo = Image.fromarray(np.clip(np.stack([120 + 80 * np.sin(xx / 37.), 100 + 90 * np.cos(yy / 29.), 90 + 60 * np.sin((xx + yy) / 50.)], -1)
                                    + rng.normal(0, 6, (300, 400, 3)), 0, 255).astype("uint8"))
    args = dict(kind="Auto-detect (recommended)")
    old = photo_match.describe
    photo_match.describe = lambda im: "kitchen, a table by a window"
    try:
        fn = next(f for _, f, _, _ in EVENTS if f.__name__ == "make_walk")
        base = ("detective office", "", "(none)", "(none)", "(none)", "(none)", "", 0, 1.0, 20, 7.5, "scribble", 512, 10, 65, 4, 0.6, 12, 0.2)
        view, shown, files, msg = fn(photo, args["kind"], *base, None, True, True)
        assert not seen and "used as it is" in msg and shown.size == photo.size          # no re-render of a photo
        view, shown, files, msg = fn(sketch_img(), args["kind"], *base, None, True, True)
        assert len(seen) == 1 and "detective office" not in seen[0][0] and "kitchen" in seen[0][0] and seen[0][1] >= 768
    finally:
        photo_match.describe = old

if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                import traceback
                fails += 1
                print("FAIL", name, type(e).__name__, e)
                traceback.print_exc()
    sys.exit(1 if fails else 0)
