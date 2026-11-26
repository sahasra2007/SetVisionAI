"""The web interface (Gradio). Built so the logic functions can be tested without a GPU: `build_ui` takes
optional renderer / editor factories, and heavy models are only loaded on first use."""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import budget, dressing, export, safety
from .camera import Camera, camera_path, orbit_cameras, rasterize, standard_shots, walkthrough_cameras
from .geometry3d import build_meshes
from .history import VersionStore
from .layout import Layout, Obj
from .learning import PreferenceModel
from .llm import apply_instruction_llm
from .presets import ANGLES, LIGHTING, MOODS, STYLES, TIMES, WEATHER, RenderSpec, apply_instruction, day_night_variants, mood_variants, script_to_spec
from .report import to_markdown
from . import home
from .depth3d import relief_glb
from .viewer import iframe_html
from . import photo_match, room_from_image, walkable
from . import angles as angles_mod, continuity, director, sketch_intel
from .texturing import textured_room_glb
from .synth import random_camera, random_layout, sketch_from_layout
from .video import parallax_frames, write_video

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NONE = "(none)"
MODELS = ["scribble", "mlsd", "lineart", "canny", "depth"]
SHOTS = ["wide_sw", "wide_ne", "medium", "close", "top"]
CUSTOM = "(my own JSON)"

PRESETS = {
    "Noir office": dict(scene="detective office", style="noir_1940s", mood="tense", time="night", weather="rain"),
    "Sci-fi corridor": dict(scene="spaceship corridor", style="scifi_corridor", mood="eerie", time="night", weather="clear"),
    "Victorian parlor": dict(scene="victorian parlor", style="victorian", mood="warm", time="dusk", weather="clear"),
    "Rustic kitchen": dict(scene="farmhouse kitchen", style="rustic", mood="warm", time="day", weather="clear"),
    "Art deco lounge": dict(scene="art deco lounge", style="art_deco", mood="romantic", time="dusk", weather="clear"),
    "Brutalist hall": dict(scene="concrete hall", style="brutalist", mood="neutral", time="day", weather="overcast"),
}

CSS = home.CSS


# ----------------------------------------------------------------------------- helpers
def to_pil(value) -> Image.Image | None:
    """Accept PIL, numpy, or Gradio editor dicts; flatten transparency onto white."""
    if value is None:
        return None
    if isinstance(value, dict):
        comp, back = value.get("composite"), value.get("background")
        value = comp if comp is not None else back  # not `or`: these are numpy arrays, and `array or x` raises the "truth value" error
        if value is None:
            return None
    if isinstance(value, np.ndarray):
        value = Image.fromarray(value.astype("uint8"))
    if not isinstance(value, Image.Image):
        return None
    if value.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", value.size, "white")
        bg.paste(value, mask=value.split()[-1])
        return bg
    return value.convert("RGB")


def _pick(v):
    return None if v in (None, "", NONE) else v


def make_spec(scene, script, style, mood, time_, weather, instruction, extras=None) -> RenderSpec:
    base = script_to_spec(script) if (script or "").strip() else RenderSpec(scene=(scene or "").strip() or "interior film set")
    spec = replace(base, style=_pick(style) or base.style, mood=_pick(mood) or base.mood,
                   time=_pick(time_) or base.time, weather=_pick(weather) or base.weather)
    if (instruction or "").strip():
        spec = apply_instruction_llm(spec, instruction) if os.environ.get("ANTHROPIC_API_KEY") else apply_instruction(spec, instruction)
    if extras:  # set by the Director tab: lighting, camera-angle wording, free prompt phrases, what the sketch contains
        spec = replace(spec, lighting=extras.get("lighting") or spec.lighting, angle=extras.get("angle") or spec.angle,
                       extra=director.merge_extra(spec.extra, extras.get("extra", ""), extras.get("intel", "")))
    return spec


def _example_list():
    d = EXAMPLES / "sketches"
    meta = json.loads((d / "captions.json").read_text()) if (d / "captions.json").exists() else {}
    return [(p, meta.get(p.name, {})) for p in sorted(d.glob("*.png"))] if d.exists() else []


def _layout_files():
    d = EXAMPLES / "layouts"
    return sorted(d.glob("*.json")) if d.exists() else []


def _mark(img: Image.Image, pts) -> Image.Image:
    out = img.copy()
    dr = ImageDraw.Draw(out)
    for i, (x, y) in enumerate(pts):
        dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline="#ff4d00", width=3)
        dr.text((x + 10, y - 8), str(i + 1), fill="#ff4d00")
    if len(pts) >= 2:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        dr.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], outline="#ff4d00", width=2)
    return out


def _sig(img: Image.Image) -> list:
    """Tiny fingerprint of a sketch: lets us tell whether the sketch in the box is still the one made from a layout."""
    return (np.asarray(img.convert("L").resize((24, 16), Image.BILINEAR), dtype=float) / 255).round(3).ravel().tolist()


def _same(a, b) -> bool:
    return bool(a) and bool(b) and len(a) == len(b) and float(np.mean(np.abs(np.array(a) - np.array(b)))) < 0.05


def _tick(progress, i, n, desc):
    """Progress-bar update that never breaks the job (progress may be missing)."""
    try:
        if progress is not None:
            progress((i, n), desc=desc)
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------- the app
def build_ui(store_dir: str = "store", default_model: str = "scribble", sam: str | None = None,
             renderer_factory=None, editor_factory=None, preload: bool = False, depth_estimator=None):
    store = VersionStore(store_dir)
    renderers: dict = {}
    editor_holder: dict = {}
    tmp_root = Path(tempfile.mkdtemp(prefix="setd_"))

    def get_renderer(model):
        if model not in renderers:
            if renderer_factory:
                renderers[model] = renderer_factory(model)
            else:
                from .renderer import Renderer  # heavy import: only when first needed
                renderers[model] = Renderer(model)
        return renderers[model]

    def get_editor():
        if "e" not in editor_holder:
            if editor_factory:
                editor_holder["e"] = editor_factory()
            else:
                from .region_edit import RegionEditor
                editor_holder["e"] = RegionEditor(sam_checkpoint=sam)
        return editor_holder["e"]

    # ---------------- Render tab logic
    def prompt_preview(scene, script, style, mood, time_, weather, instruction, extras=None):
        try:
            return make_spec(scene, script, style, mood, time_, weather, instruction, extras).prompt()
        except Exception as e:  # noqa: BLE001
            return f"(could not build prompt: {e})"

    def apply_preset(name):
        p = PRESETS.get(name)
        if not p:
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return p["scene"], p["style"], p["mood"], p["time"], p["weather"]

    def surprise():
        return (random.choice(list(STYLES)), random.choice(list(MOODS)), random.choice(list(TIMES)), random.choice(list(WEATHER)))

    def load_example(evt: gr.SelectData):
        items = _example_list()
        if not items or evt.index >= len(items):
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        path, meta = items[evt.index]
        return (Image.open(path).convert("RGB"), meta.get("scene", "interior film set"), meta.get("style", NONE),
                meta.get("mood", NONE), meta.get("time", NONE), meta.get("weather", NONE))

    def home_example(evt: gr.SelectData):
        return (*load_example(evt), gr.update(selected="render"))

    def sample_sketch(style):
        rng = np.random.default_rng()
        lay = random_layout(rng, style=_pick(style))
        sk, _, _ = sketch_from_layout(lay, random_camera(lay, rng), (576, 384), rng)
        return ImageOps.invert(sk.convert("L")).convert("RGB"), lay.room_type.replace("_", " "), lay.style

    def use_drawing(drawing):
        img = to_pil(drawing)
        if img is None:
            raise gr.Error("Draw something first, then click again.")
        return img

    def do_render(sketch, scene, script, style, mood, time_, weather, instruction, n, seed, strict, steps,
                  guidance, model, max_side, link=None, extras=None, progress=gr.Progress(track_tqdm=True)):
        img = to_pil(sketch)
        if img is None:
            return [], None, [], "**Add a sketch first**: upload one, click an example below the sketch box, or press *Sample sketch*."
        t0 = time.time()
        try:
            spec = make_spec(scene, script, style, mood, time_, weather, instruction, extras)
            t_load = time.time()
            r = get_renderer(model)
            load_s = time.time() - t_load
            images, cond = r.render(img, spec, n=int(n), seed=int(seed), steps=int(steps), guidance=float(guidance),
                                    control_scale=float(strict), max_side=int(max_side))
        except Exception as e:  # noqa: BLE001  (show it in the page instead of a blank "Error")
            return [], None, [], f"**Render failed:** `{type(e).__name__}: {e}`  \nSee the Colab/terminal log for the full traceback."
        params = {"prompt": spec.prompt(), "spec": spec.__dict__, "model": model, "control_scale": float(strict)}
        if link and _same(link.get("sig"), _sig(img)):  # still the sketch made from a layout: remember where it came from
            params["link"] = {"layout": link["layout"], "camera": link["camera"]}
        ids = [store.add(im, cond, {**params, "seed": int(seed) + i}) for i, im in enumerate(images)]
        gallery = [(im, f"#{i + 1}  ·  {vid}") for i, (im, vid) in enumerate(zip(images, ids))]
        dev = getattr(r, "device", "?")
        warn = "  \n**Running on the CPU: this is very slow.** In Colab choose Runtime > Change runtime type > T4 GPU." if dev == "cpu" else ""
        load_note = f" (model loading took {load_s:.0f}s: first render only)" if load_s > 5 else ""
        return gallery, cond, ids, f"**Done** in {time.time() - t0:.0f}s on `{dev}` with `{model}`{load_note}. Click an image to review it.{warn}"

    def on_pick(ids, evt: gr.SelectData):
        i = evt.index if isinstance(evt.index, int) else 0
        if not ids or i >= len(ids):
            return "", "Nothing selected."
        r = store.get(ids[i])
        return ids[i], f"**{ids[i]}** · status **{r['status']}** · seed {r['params'].get('seed')}  \n`{r['params'].get('prompt', '')[:260]}`"

    def quick_review(sel, action):
        if not sel:
            raise gr.Error("Click one of the rendered images first.")
        store.set_status(sel, action)
        return f"Saved: **{sel}** is now **{action}**."

    def send_to_edit(sel):
        if not sel:
            raise gr.Error("Click one of the rendered images first.")
        return store.image(sel), gr.update(selected="edit")

    # ---------------- Edit tab logic
    def add_point(img, pts, evt: gr.SelectData):
        if img is None:
            return pts, None, "Upload or send an image first."
        pts = list(pts) + [(int(evt.index[0]), int(evt.index[1]))]
        return pts, _mark(img, pts), f"{len(pts)} point(s). Box mode uses the first two as opposite corners."

    def clear_pts(img):
        return [], img, "Points cleared."

    def do_edit(img, pts, prompt, mode, sel, progress=gr.Progress(track_tqdm=True)):
        if img is None or not pts:
            raise gr.Error("Add an image and click the area to change (two corners in Box mode).")
        try:
            ed = get_editor()
            if mode.startswith("Box"):
                if len(pts) < 2:
                    raise gr.Error("Box mode needs two clicks: opposite corners of the area.")
                (x0, y0), (x1, y1) = pts[0], pts[1]
                mask = ed.mask_from_box(img.size, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
            else:
                mask = ed.mask_from_points(img, pts)
            out = ed.edit(img, mask, prompt)
        except gr.Error:
            raise
        except Exception as e:  # noqa: BLE001
            return None, f"**Edit failed:** `{type(e).__name__}: {e}`"
        vid = store.add(out, Image.fromarray(mask).convert("RGB"), {"edit": prompt, "points": pts}, parent=sel or None)
        return out, f"Saved as version **{vid}**."

    # ---------------- History tab logic
    def refresh_history(flt):
        recs = list(reversed(store.list(None if flt == "all" else flt)))[:48]
        items, ids = [], []
        for r in recs:
            try:
                items.append((store.image(r["id"]), f"{r['id']} · {r['status']}"))
                ids.append(r["id"])
            except Exception:  # noqa: BLE001
                continue
        return items, ids

    def hist_pick(ids, evt: gr.SelectData):
        i = evt.index if isinstance(evt.index, int) else 0
        if not ids or i >= len(ids):
            return "", "Nothing selected."
        r = store.get(ids[i])
        com = "\n".join(f"- **{c['author']}**: {c['text']}" for c in r["comments"]) or "_no comments yet_"
        return ids[i], f"### {ids[i]} · {r['status']}\n`{r['params'].get('prompt', '')[:300]}`\n\n{com}"

    def hist_act(vid, status, author, text):
        if not vid:
            raise gr.Error("Click a version first.")
        if (text or "").strip():
            store.comment(vid, author or "reviewer", text)
        if status and status != "(keep)":
            store.set_status(vid, status)
        r = store.get(vid)
        com = "\n".join(f"- **{c['author']}**: {c['text']}" for c in r["comments"]) or "_no comments yet_"
        return f"### {vid} · {r['status']}\n\n{com}"

    # ---------------- Plan tab logic
    def load_layout(name):
        for p in _layout_files():
            if p.stem == name:
                return p.read_text()
        return gr.update()

    def _layout(text) -> Layout:
        try:
            return Layout.from_dict(json.loads(text))
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"Layout problem: {e}")

    def run_plan(text, subject):
        lay = _layout(text)
        cams = [Camera.from_dict(c) for c in lay.cameras] or standard_shots(lay, (subject or "").strip() or None)
        report = to_markdown(safety.check(lay, cams), "Safety check", safety.rule_note())
        est = budget.to_markdown(budget.estimate(lay))
        shots = []
        for cam in cams:
            v = rasterize(build_meshes(lay, ceiling=not cam.no_ceiling), cam, (576, 384))
            shots += [(Image.fromarray(v.shaded()), f"{cam.name} · {cam.lens_mm:.0f} mm"), (Image.fromarray(v.lines()), f"{cam.name} lines")]
        out = Path(tempfile.mkdtemp(dir=tmp_root))
        meshes = build_meshes(lay)
        export.to_glb(meshes, out / "scene.glb")
        export.to_glb(build_meshes(lay, ceiling=False), out / "scene_view.glb")  # no ceiling: you can see inside while rotating
        export.to_obj(meshes, out / "scene.obj")
        export.blender_script(meshes, cams, out / "scene_blender.py")
        files = [str(out / n) for n in ("scene.glb", "scene.obj", "scene.mtl", "scene_blender.py")]
        return shots, report, est, files, str(out / "scene_view.glb")

    def add_dressing(text, n):
        lay = _layout(text)
        added = [o.name for s in dressing.suggest(lay, n=int(n)) if (o := dressing.apply(lay, s))]
        msg = ("Added: " + ", ".join(added)) if added else "No more props fit (or none match this style/room)."
        return json.dumps(lay.to_dict(), indent=1), msg

    PROP_SIZES = {"sofa": (2.0, 0.9, 0.85), "armchair": (0.9, 0.9, 0.9), "chair": (0.5, 0.5, 0.9), "desk": (1.4, 0.7, 0.75),
                  "table": (1.2, 0.8, 0.75), "bed": (2.0, 1.6, 0.5), "shelf": (1.0, 0.35, 1.9), "cabinet": (1.0, 0.5, 1.8),
                  "lamp": (0.3, 0.3, 1.5), "plant": (0.4, 0.4, 1.0), "rug": (2.0, 1.4, 0.02), "mirror": (0.6, 0.1, 1.5),
                  "bench": (1.2, 0.4, 0.45)}

    def prop_names(text, current):
        try:
            names = [o.name for o in Layout.from_dict(json.loads(text)).objects]
        except Exception:  # noqa: BLE001  (half-edited JSON: leave the list as it is)
            return gr.update()
        return gr.update(choices=names, value=current if current in names else None)

    def add_prop(text, kind):
        lay = _layout(text)
        w, d, h = PROP_SIZES.get(kind, (1.0, 1.0, 1.0))
        names, i = {o.name for o in lay.objects}, 1
        while f"{kind}_{i}" in names:
            i += 1
        lay.objects.append(Obj(name=f"{kind}_{i}", kind=kind, x=lay.width / 2, y=lay.depth / 2, w=w, d=d, h=h, acquire="buy"))
        return json.dumps(lay.to_dict(), indent=1), f"Added **{kind}_{i}** in the middle of the room. Pick it in the list and use the arrows to move it."

    def move_prop(text, name, dx, dy):
        lay = _layout(text)
        o = next((o for o in lay.objects if o.name == name), None)
        if o is None:
            raise gr.Error("Pick a prop in the list first.")
        o.x = round(min(max(o.x + dx, 0.1), lay.width - 0.1), 2)
        o.y = round(min(max(o.y + dy, 0.1), lay.depth - 0.1), 2)
        return json.dumps(lay.to_dict(), indent=1), f"Moved **{name}** to ({o.x:g}, {o.y:g}) m."

    def remove_prop(text, name):
        lay = _layout(text)
        if not any(o.name == name for o in lay.objects):
            raise gr.Error("Pick a prop in the list first.")
        lay.objects = [o for o in lay.objects if o.name != name]
        return json.dumps(lay.to_dict(), indent=1), f"Removed **{name}**."

    def layout_to_sketch(text, cam_name):
        lay = _layout(text)
        cams = {c.name: c for c in standard_shots(lay)}
        cam = cams.get(cam_name) or next(iter(cams.values()))
        sk, _, _ = sketch_from_layout(lay, cam, (576, 384), np.random.default_rng())
        img = ImageOps.invert(sk.convert("L")).convert("RGB")
        link = {"layout": json.dumps(lay.to_dict()), "camera": asdict(cam), "sig": _sig(img)}
        return img, lay.room_type.replace("_", " "), lay.style or NONE, gr.update(selected="render"), link

    # ---------------- Learn tab logic
    def learn_refresh(scene):
        m = PreferenceModel().fit(store.list())
        if m.n == 0:
            return [], "No approved/rejected renders yet. Review a few in the Render or History tab, then come back.", []
        rows = [[f, v, d["approval"], d["n"]] for f, vals in m.summary().items() for v, d in vals.items() if f in ("style", "mood", "time", "weather")]
        recs = m.recommend(RenderSpec(scene=scene or "interior film set"), top=3)
        md = "\n".join(f"{i + 1}. **{r.style}**, {r.mood}, {r.time}, {r.weather} (score {sc:.2f})" for i, (r, sc) in enumerate(recs))
        return rows, f"Based on **{m.n}** reviewed renders:\n\n{md}", [r.__dict__ for r, _ in recs]

    def apply_rec(recs):
        if not recs:
            raise gr.Error("Press *Learn from my reviews* first.")
        r = recs[0]
        return r.get("style") or NONE, r.get("mood") or NONE, r.get("time") or NONE, r.get("weather") or NONE, gr.update(selected="render")

    # ---------------- 3D & video logic
    depth_cache: dict = {}

    def get_depth(img: Image.Image):
        key = (img.size, hash(img.tobytes()))
        if depth_cache.get("key") != key:
            fn = depth_estimator
            if fn is None:
                from .depth3d import estimate_depth as fn  # downloads a small pretrained depth model on first use
            depth_cache.update(key=key, depth=fn(img))
        return depth_cache["depth"]

    def make_room_3d(text, hide_ceiling, source="Match the render in B (recommended)", render_img=None, progress=gr.Progress(track_tqdm=True)):
        """Section A. From the render in section B when there is one (the room is inferred from THAT picture and written
        into the layout box, so the videos match too); otherwise from the layout in the Plan a set tab."""
        pil = to_pil(render_img)
        note = ""
        if str(source).startswith("Match"):
            if pil is None:
                note = ("ℹThere is no render in section B yet, so this is the room from the *Plan a set* tab. Put a render in B "
                        "(button in the Render tab, or upload one) and press Build 3D model again to get a room that matches it.")
            else:
                _tick(progress, 0, 3, "Estimating depth")
                try:
                    depth = get_depth(pil)
                    _tick(progress, 1, 3, "Finding the furniture")
                    lay, n = room_from_image.infer_layout(pil, depth)
                except Exception as e:  # noqa: BLE001
                    raise gr.Error(f"Could not build a room from the render: {type(e).__name__}: {e}")
                _tick(progress, 2, 3, "Building the room")
                out = Path(tempfile.mkdtemp(dir=tmp_root)) / "room.glb"
                export.to_glb(build_meshes(lay, ceiling=not hide_ceiling), out)
                msg = (f"Built from the render in B: a {lay.width:.1f} × {lay.depth:.1f} m room with {len(lay.objects)} props and "
                       f"{len(lay.openings)} window/door openings, coloured like the picture. The layout is now in the *Plan a set* tab "
                       "(edit it there), and the videos below use it. It is a blockout of what the picture shows: things the camera never saw are not in it.")
                return str(out), json.dumps(lay.to_dict(), indent=2), msg
        lay = _layout(text)
        out = Path(tempfile.mkdtemp(dir=tmp_root)) / "room.glb"
        export.to_glb(build_meshes(lay, ceiling=not hide_ceiling), out)
        return str(out), gr.update(), note

    def make_room_video(text, kind, quality, frames, fps, progress=gr.Progress()):
        lay = _layout(text)
        n, fps = int(frames), int(fps)
        ai = str(quality).startswith("AI")
        if ai and n > 36:
            n = 36  # one model call per frame: keep it bearable
        walk = str(kind).startswith("Walk")
        cams = camera_path(walkthrough_cameras(lay), n) if walk else orbit_cameras(lay, n)
        meshes = build_meshes(lay, ceiling=walk)
        size = (512, 384)
        spec = RenderSpec(scene=f"interior {lay.room_type.replace('_', ' ')}", style=lay.style)
        frames_out, r = [], None
        try:
            if ai:
                r = get_renderer("depth")
            for i, cam in enumerate(cams):
                _tick(progress, i, len(cams), "Drawing frame" if not ai else "AI-rendering frame (slow)")
                view = rasterize(meshes, cam, size)
                if ai:
                    frames_out.append(np.array(r.render_cond(Image.fromarray(view.depth_image()), spec, n=1, seed=0, steps=15)[0]))
                else:
                    frames_out.append(view.shaded())
        except Exception as e:  # noqa: BLE001
            return None, f"**Video failed:** `{type(e).__name__}: {e}`"
        out = Path(tempfile.mkdtemp(dir=tmp_root)) / "video.mp4"
        write_video(frames_out, out, fps)
        note = " AI frames are generated one by one, so expect some flicker." if ai else ""
        cap = f" (capped at {n} frames)" if ai and int(frames) > n else ""
        return str(out), f"{len(frames_out)} frames, {len(frames_out) / fps:.1f}s{cap}.{note}"

    def send_to_3d(sel):
        if not sel:
            raise gr.Error("Click one of the rendered images first.")
        link = store.get(sel)["params"].get("link")
        if link:  # the render came from a layout: show THAT room on the left so both sides match
            return (store.image(sel), gr.update(selected="threed"), link["layout"],
                    "The room on the left is the layout this render was made from, so the two match.")
        return (store.image(sel), gr.update(selected="threed"), gr.update(),
                "ℹThis render was not made from a layout. Press **Build 3D model** in section A: the room is built from THIS render "
                "(its size, furniture, colours and windows), so A and B match. For a walkable, textured version use the **Walk through** tab.")

    def make_relief_3d(img, progress=gr.Progress()):
        pil = to_pil(img)
        if pil is None:
            raise gr.Error("Send a render here (Render tab, button) or upload an image first.")
        _tick(progress, 0, 2, "Estimating depth")
        try:
            depth = get_depth(pil)
            out = Path(tempfile.mkdtemp(dir=tmp_root)) / "relief.glb"
            relief_glb(pil, depth, out)
        except Exception as e:  # noqa: BLE001
            return None, f"**3D failed:** `{type(e).__name__}: {e}`"
        return str(out), "3D relief ready: drag to rotate. It is a picture draped over estimated depth, so only small turns look right."

    def make_relief_video(img, mode, frames, amount, progress=gr.Progress()):
        pil = to_pil(img)
        if pil is None:
            raise gr.Error("Send a render here (Render tab, button) or upload an image first.")
        _tick(progress, 0, 2, "Estimating depth")
        try:
            frames_out = parallax_frames(pil, get_depth(pil), n=int(frames), mode="dolly" if str(mode).startswith("Dolly") else "orbit",
                                         amount=float(amount))
            out = Path(tempfile.mkdtemp(dir=tmp_root)) / "move.mp4"
            write_video(frames_out, out, 24)
        except Exception as e:  # noqa: BLE001
            return None, f"**Video failed:** `{type(e).__name__}: {e}`"
        return str(out), f"{len(frames_out)} frames. Large camera moves tear the picture; keep the slider small."

    def texture_room(sel):
        if not sel:
            raise gr.Error("Click one of the rendered images first (Render tab), then come back.")
        link = store.get(sel)["params"].get("link")
        if not link:
            return None, ("ℹThis render was not made from a layout, so there is no 3D room to paint it on. "
                          "In **Plan a set** press *Make a sketch from this layout → Render*, render it, click the result, then come back.")
        try:
            lay = Layout.from_dict(json.loads(link["layout"]))
            cam = Camera.from_dict(link["camera"])
            out = Path(tempfile.mkdtemp(dir=tmp_root)) / "painted_room.glb"
            frac = textured_room_glb(lay, cam, store.image(sel), out)
        except Exception as e:  # noqa: BLE001
            return None, f"**Painting failed:** `{type(e).__name__}: {e}`"
        return str(out), (f"**{frac:.0%}** of the room's surface is painted from your render; the rest is plain colour because that camera "
                          "could not see it. Drag to rotate: it looks best near the original view. Painted details can sit slightly off their surface "
                          "because the AI does not follow every line exactly.")

    # ---------------- Director tab: assistant, sketch intelligence, camera angles, look comparison
    def _state_md(st):
        bits = []
        if st.get("lighting"):
            bits.append(f"lighting **{st['lighting'].replace('_', ' ')}**")
        if st.get("angle"):
            bits.append(f"camera wording **{st['angle'].replace('_', ' ')}**")
        if st.get("extra"):
            bits.append(f"extra prompt text “{st['extra']}”")
        if st.get("intel"):
            bits.append("what the sketch contains (added to the prompt)")
        return ("Active on every render: " + " · ".join(bits)) if bits else "No director changes are active."

    def director_apply(text, style, mood, time_, weather, state):
        if not (text or "").strip():
            raise gr.Error("Type what you want first, e.g. “make it night and raining, low angle, creepier, add a chandelier”.")
        d = director.interpret(text)
        st = dict(state or {})
        if d.lighting:
            st["lighting"] = d.lighting
        if d.angle:
            st["angle"] = d.angle
        if d.extra:
            st["extra"] = director.merge_extra(st.get("extra", ""), *d.extra)
        pick = lambda cur, new: new if new else cur  # noqa: E731
        md = ("**Understood** (" + d.source + "):  \n" + "  \n".join("• " + n for n in d.notes) +
              "  \n\n" + _state_md(st) + "  \nNow press **Render** in the Render tab (the prompt box there shows the result).")
        return (pick(style, d.style), pick(mood, d.mood), pick(time_, d.time), pick(weather, d.weather),
                st.get("lighting") or NONE, st.get("angle") or NONE, st, md)

    def director_reset():
        return {}, NONE, NONE, "Director changes cleared (style, mood, time and weather stay as set in the Render tab)."

    def set_lighting(val, state):
        st = dict(state or {})
        st["lighting"] = None if val in (None, NONE) else val
        return st

    def set_angle(val, state):
        st = dict(state or {})
        st["angle"] = None if val in (None, NONE) else val
        return st

    def intel_run(sketch, sel, which, add, state):
        img = to_pil(sketch) if str(which).startswith("The sketch") else (store.image(sel) if sel else None)
        if img is None:
            raise gr.Error("Add a sketch in the Render tab (or click a render there and choose “The selected render”).")
        try:
            small = img.copy()
            small.thumbnail((1024, 1024))
            items = sketch_intel.analyse(small, get_depth(small))
        except Exception as e:  # noqa: BLE001
            return state, f"**Analysis failed:** `{type(e).__name__}: {e}`"
        phrase = sketch_intel.prompt_phrase(items)
        st = dict(state or {})
        st["intel"] = phrase if add else ""
        tail = (f"\n\nAdded to the prompt: `{phrase}`" if (add and phrase) else "") if items else ""
        hint = "\n\n_Line drawings are harder to read than renders: if names look wrong, render first and analyse the render._" if str(which).startswith("The sketch") else ""
        return st, sketch_intel.report_md(items) + tail + hint

    def angles_run(which, walk_img, sel, picked, progress=gr.Progress(track_tqdm=True)):
        img = store.image(sel) if (str(which).startswith("The selected") and sel) else to_pil(walk_img)
        if img is None:
            raise gr.Error("Click a render in the Render tab first (or put a picture in the Walk through tab).")
        try:
            names = [n for n in (picked or []) if n in angles_mod.VIEWS] or list(angles_mod.VIEWS)
            sheet = angles_mod.standard_views(img, get_depth(img), names)
        except Exception as e:  # noqa: BLE001
            return [], f"**Failed:** `{type(e).__name__}: {e}`"
        return [(im, cap) for im, cap in sheet], ("Viewpoints made from the same picture. Small moves only: gaps behind objects are filled in by smearing, "
                                                  "so large angles look wrong. For big camera changes use *Plan a set*.")

    def mood_board(sketch, scene, script, style, mood, time_, weather, instr, kind, seed, strict, steps, guidance, model, max_side,
                   state, progress=gr.Progress(track_tqdm=True)):
        img = to_pil(sketch)
        if img is None:
            raise gr.Error("Add a sketch in the Render tab first.")
        try:
            base = make_spec(scene, script, style, mood, time_, weather, instr, state)
            if str(kind).startswith("Times"):
                specs = [(t, replace(base, time=t)) for t in ("day", "golden_hour", "dusk", "night")]
            elif str(kind).startswith("Lighting"):
                specs = [(k, replace(base, lighting=k)) for k in ("high_key", "low_key", "chiaroscuro", "practicals")]
            else:
                specs = [(m, replace(base, mood=m)) for m in ("tense", "warm", "eerie", "romantic")]
            r = get_renderer(model)
            out, ids = [], []
            for i, (label, sp) in enumerate(specs):
                _tick(progress, i, len(specs), f"Rendering {label}")
                images, cond = r.render(img, sp, n=1, seed=int(seed), steps=int(steps), guidance=float(guidance),
                                        control_scale=float(strict), max_side=int(max_side))
                vid = store.add(images[0], cond, {"prompt": sp.prompt(), "spec": sp.__dict__, "model": model, "seed": int(seed), "variant": label})
                out.append((images[0], f"{label.replace('_', ' ')} · {vid}"))
                ids.append(vid)
        except Exception as e:  # noqa: BLE001
            return [], f"**Failed:** `{type(e).__name__}: {e}`"
        return out, "Same sketch and seed, one thing changed. All saved in *History & review*: pick two there and press **Compare** to see the differences."

    # ---------------- walk-through (sketch/render -> walkable 3D)
    def make_walk(src, kind, scene, script, style, mood, time_, weather, instr, seed, strict, steps, guidance, model,
                  max_side, far, fov, cell, solid, maxel, cut, extras=None, auto_desc=True, sharpen=True,
                  progress=gr.Progress(track_tqdm=True)):
        img = to_pil(src)
        if img is None:
            raise gr.Error("Add a sketch or a render first (upload, or press under a render in the Render tab).")
        t0 = time.time()
        try:
            kind = str(kind)
            if kind.startswith("Auto"):  # a colour photo or render is used as it is; only a drawing gets rendered
                is_sketch = photo_match.looks_like_sketch(img)
            else:
                is_sketch = kind.startswith("Sketch")
            note = "sketch → AI render" if is_sketch else "your picture, used as it is"
            shown = img
            if is_sketch:
                _tick(progress, 0, 5, "Looking at your sketch")
                auto = photo_match.describe(img) if auto_desc else ""
                spec = make_spec(photo_match.scene_text(scene, auto), script, style, mood, time_, weather, instr, extras)
                _tick(progress, 1, 5, "Rendering the sketch")
                # render at least 768 px: the 3D scene can only be as sharp as the picture it is built from
                shown = get_renderer(model).render(img, spec, n=1, seed=int(seed), steps=int(steps), guidance=float(guidance),
                                                   control_scale=float(strict), max_side=max(int(max_side), 768))[0][0]
            elif max(shown.size) > 1024:
                shown = shown.copy()
                shown.thumbnail((1024, 1024))
            _tick(progress, 2, 5, "Estimating depth")
            depth = photo_match.refine_depth(shown, get_depth(shown))
            tex = None
            if sharpen:
                _tick(progress, 3, 5, "Sharpening the texture")
                tex = photo_match.sharpen_texture(shown)
            _tick(progress, 4, 5, "Finding the elements")
            res = walkable.make_walkable(shown, depth, tempfile.mkdtemp(dir=tmp_root), max_elems=int(maxel), fov=float(fov),
                                         far=float(far), step=int(cell), solidity=float(solid), cut=float(cut), texture=tex)
        except Exception as e:  # noqa: BLE001
            return "", None, None, f"**Walk-through failed:** `{type(e).__name__}: {e}`"
        n = len(res["elements"]) - 1
        msg = (f"**{n} elements** found ({res['method']}; {note}) in {time.time() - t0:.0f}s. Drag to look, **W A S D** to walk, click any object to select it, "
               "then **Inspect** (orbit it), **Fly to**, **Only this** or **Hide**. Everything is built from one picture, so the backs of objects and "
               "what is behind them are guessed. Walk a few metres, not across the whole room. Needs internet in your browser (loads three.js).")
        return iframe_html(res["page"]), shown, [res["html"], res["glb"]], msg

    def send_to_walk(sel):
        if not sel:
            raise gr.Error("Click one of the rendered images first.")
        return store.image(sel), "Already a render / photo", gr.update(selected="walk")

    # ---------------- history: compare, continuity, sign-off
    def _spec_of(rec):
        raw = (rec.get("params") or {}).get("spec")
        if not isinstance(raw, dict):
            return None
        return RenderSpec(**{k: v for k, v in raw.items() if k in RenderSpec.__dataclass_fields__})

    def _fmt(findings):
        return "\n".join(f"- **{f.level}** {('(' + f.where + ') ') if f.where else ''}{f.message}" for f in findings) or "- nothing notable"

    def cmp_set_a(vid):
        if not vid:
            raise gr.Error("Click a version in the gallery first.")
        return vid, f"A = `{vid}`"

    def cmp_set_b(vid):
        if not vid:
            raise gr.Error("Click a version in the gallery first.")
        return vid, f"B = `{vid}`"

    def cmp_run(a, b):
        if not a or not b:
            raise gr.Error("Pick two versions: click one, press “Use as A”, then click another and press “Use as B”.")
        ra, rb = store.get(a), store.get(b)
        sa, sb = _spec_of(ra), _spec_of(rb)
        finds = list(continuity.compare_specs(sa, sb)) if sa and sb else []
        if sa and sb:
            for f in ("lighting", "angle", "extra"):
                if getattr(sa, f) != getattr(sb, f):
                    finds.append(continuity.Finding("info", f"{f}_changed", f"{f} {getattr(sa, f)!r} -> {getattr(sb, f)!r}"))
        look = continuity.compare_renders(store.image(a), store.image(b))
        md = (f"### A `{a}` ({ra['status']}) vs B `{b}` ({rb['status']})\n**Settings that differ**\n{_fmt(finds)}\n\n"
              f"**Look**: colour difference ΔE {look['palette_delta_e']:.1f}, brightness Δ {look['brightness_diff']:.1f}, contrast Δ {look['contrast_diff']:.1f}\n"
              f"{_fmt(look['findings'])}")
        return store.side_by_side(a, b), md

    def cont_run():
        recs = sorted(store.list("approved"), key=lambda r: r["time"])
        if len(recs) < 2:
            raise gr.Error("Approve at least two versions first: continuity compares every approved shot with the first one.")
        shots = [{"name": r["id"], "image": store.image(r["id"]), "spec": _spec_of(r)} for r in recs]
        return "### Continuity of approved shots (each compared with the first)\n" + _fmt(continuity.continuity_report(shots))

    def hist_signoff(vid, reviewer, decision, note, required):
        if not vid:
            raise gr.Error("Click a version in the gallery first.")
        try:
            store.sign_off(vid, reviewer, decision, note, int(required or 1))
        except ValueError as e:
            raise gr.Error(f"Sign-off failed: {e} (a reviewer name and a decision are needed).") from e
        return store.review_summary(vid)

    # ---------------- layout
    import inspect
    theme, launch_opts = gr.themes.Soft(primary_hue="stone", secondary_hue="stone", neutral_hue="stone"), {}
    try:
        moved = "theme" in inspect.signature(gr.Blocks.launch).parameters  # Gradio 6 moved theme/css to launch()
    except (TypeError, ValueError):
        moved = False
    if moved:
        blocks, launch_opts = gr.Blocks(title="SetVisionAI"), {"theme": theme, "css": CSS}
    else:
        try:
            blocks = gr.Blocks(title="SetVisionAI", theme=theme, css=CSS)
        except TypeError:
            blocks = gr.Blocks(title="SetVisionAI")

    with blocks as demo:
        gr.HTML(home.navbar_html())
        ids_state, sel_state, recs_state, pts_state = gr.State([]), gr.State(""), gr.State([]), gr.State([])
        link_state = gr.State(None)
        dir_state, cmp_a, cmp_b = gr.State({}), gr.State(""), gr.State("")
        with gr.Tabs() as tabs:
            # ===== HOME
            with gr.Tab("Home", id="home"):
                sk_uri, room_uri = home.hero_images(EXAMPLES)
                gr.HTML(home.hero_html(sk_uri, room_uri))
                gr.HTML(home.features_html())
                gr.HTML("<div class='ssec'>Start from an example</div><div class='ssub'>Click a sketch to open it in the studio.</div>")
                home_gal = gr.Gallery(value=[(str(p), m.get("title", p.stem)) for p, m in _example_list()], columns=4, height=200,
                                      allow_preview=False, show_label=False, object_fit="cover")
                gr.HTML(home.footer_html())

            # ===== RENDER
            with gr.Tab("Render", id="render"):
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("<span class='step'>① Sketch</span>")
                        sketch_in = gr.Image(label="Your sketch (dark lines on light paper work best)", type="pil",
                                             sources=["upload", "clipboard"], height=300)
                        gr.Markdown("Click an example to try it, or generate a random one:")
                        ex_gal = gr.Gallery(value=[(str(p), m.get("title", p.stem)) for p, m in _example_list()], columns=4, height=150,
                                            allow_preview=False, show_label=False, object_fit="cover")
                        with gr.Row():
                            sample_btn = gr.Button("Sample sketch", size="sm")
                            sample_style = gr.Dropdown([NONE] + list(STYLES), value=NONE, label="…in style", scale=2)
                        with gr.Accordion("Draw your own", open=False):
                            try:
                                pad = gr.Sketchpad(label="Draw with the pen", canvas_size=(768, 512))
                            except Exception:  # noqa: BLE001  (older Gradio)
                                pad = gr.Image(label="Draw (upload a drawing instead)", type="pil")
                            use_pad = gr.Button("Use this drawing as the sketch", size="sm")

                        gr.Markdown("<span class='step'>② Describe</span>")
                        preset = gr.Radio(list(PRESETS), label="Quick looks", value=None)
                        scene = gr.Textbox(label="Scene", value="detective office")
                        with gr.Row():
                            style = gr.Dropdown([NONE] + list(STYLES), value=NONE, label="Style")
                            mood = gr.Dropdown([NONE] + list(MOODS), value=NONE, label="Mood")
                        with gr.Row():
                            time_ = gr.Dropdown([NONE] + list(TIMES), value=NONE, label="Time of day")
                            weather = gr.Dropdown([NONE] + list(WEATHER), value=NONE, label="Weather")
                        instr = gr.Textbox(label="Tweak in plain words (optional)", placeholder="make it feel more cramped / brighter / foggy")
                        with gr.Accordion("Or paste scene text from a script", open=False):
                            script = gr.Textbox(label="Scene text (INT. OFFICE - NIGHT ...)", lines=3)
                        surprise_btn = gr.Button("Surprise me", size="sm")
                        prompt_box = gr.Textbox(label="Prompt that will be used", interactive=False, lines=3)
                        with gr.Accordion("Advanced", open=False):
                            model = gr.Dropdown(MODELS + ([default_model] if default_model not in MODELS else []), value=default_model, label="Sketch model (pretrained, or your fine-tuned folder)")
                            n = gr.Slider(1, 6, 1, step=1, label="Variations (each one adds time)")
                            strict = gr.Slider(0.3, 1.5, 1.0, step=0.05, label="Sketch strictness (lower = more freedom)")
                            steps = gr.Slider(10, 40, 20, step=1, label="Quality steps (more = slower)")
                            guidance = gr.Slider(3, 12, 7.5, step=0.5, label="Prompt strength")
                            seed = gr.Number(0, label="Seed", precision=0)
                            max_side = gr.Dropdown([512, 640, 768], value=512, label="Image size (long side; bigger = slower)")
                        go = gr.Button("Render", variant="primary", size="lg")
                    with gr.Column(scale=6):
                        gr.Markdown("<span class='step'>③ Results</span>")
                        status = gr.Markdown("Add a sketch and press **Render**. The **first** render also downloads and loads the models, which can take several minutes; later renders are much faster.", elem_id="status")
                        gal = gr.Gallery(label="Renders (click one to review)", columns=2, height=430, object_fit="contain", allow_preview=True)
                        sel_info = gr.Markdown("")
                        with gr.Row():
                            approve = gr.Button("Approve", size="sm")
                            reject = gr.Button("Reject", size="sm")
                            changes = gr.Button("Needs changes", size="sm")
                            to_edit = gr.Button("Edit a region…", size="sm")
                            to_3d = gr.Button("3D / video…", size="sm")
                            to_walk = gr.Button("Walk through it…", size="sm")
                        with gr.Accordion("What the model saw (your sketch, cleaned up)", open=False):
                            cond_view = gr.Image(label="Conditioning image", interactive=False)

            # ===== DIRECTOR
            with gr.Tab("Director", id="director"):
                gr.Markdown("**Direct the look in plain words.** Changes here apply to every render, walk-through and mood board until you reset them.")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 1 · Director assistant")
                        dir_in = gr.Textbox(label="Tell the assistant what you want", lines=2,
                                            placeholder="make it night, raining, low angle, creepier, add a chandelier")
                        with gr.Row():
                            dir_btn = gr.Button("Apply", variant="primary")
                            dir_reset_btn = gr.Button("↺ Clear director changes")
                        with gr.Row():
                            light_dd = gr.Dropdown([NONE] + list(LIGHTING), value=NONE, label="Cinematic lighting")
                            angle_dd = gr.Dropdown([NONE] + list(ANGLES), value=NONE, label="Camera-angle wording")
                        dir_md = gr.Markdown("")
                        gr.Markdown("### 2 · Sketch intelligence")
                        intel_src = gr.Radio(["The sketch in the Render tab", "The selected render"], value="The sketch in the Render tab", label="Analyse")
                        intel_add = gr.Checkbox(True, label="Tell the AI what the picture contains (adds a composition phrase to the prompt)")
                        intel_btn = gr.Button("Find the objects and where they are", variant="primary")
                        intel_md = gr.Markdown("")
                    with gr.Column():
                        gr.Markdown("### 3 · Camera angles from a render")
                        ang_src = gr.Radio(["The selected render", "The picture in the Walk through tab"], value="The selected render", label="Use")
                        ang_pick = gr.CheckboxGroup(list(angles_mod.VIEWS), value=list(angles_mod.VIEWS), label="Viewpoints")
                        ang_btn = gr.Button("Make viewpoints", variant="primary")
                        ang_msg = gr.Markdown("")
                        ang_gal = gr.Gallery(label="Viewpoints", columns=3, height=380, object_fit="contain", allow_preview=True)
                        gr.Markdown("### 4 · Mood board (compare looks of the same sketch)")
                        mb_kind = gr.Radio(["Moods", "Times of day", "Lighting setups"], value="Moods", label="Vary")
                        mb_btn = gr.Button("Render 4 variations", variant="primary")
                        mb_msg = gr.Markdown("")
                        mb_gal = gr.Gallery(label="Variations (saved to History)", columns=2, height=380, object_fit="contain", allow_preview=True)

            # ===== EDIT
            with gr.Tab("Edit region", id="edit"):
                gr.Markdown("Change one part of a render. **Box mode:** click two opposite corners of the area. "
                            "**Smart mode:** click on the object (needs the optional SAM model).")
                with gr.Row():
                    with gr.Column():
                        edit_src = gr.Image(label="Click the area to change", type="pil", sources=["upload"], height=380)
                        edit_msg = gr.Markdown("")
                        with gr.Row():
                            mode = gr.Radio(["Box (two clicks)", "Smart (SAM click)"], value="Box (two clicks)", label="Selection")
                            clear_btn = gr.Button("Clear points", size="sm")
                        edit_prompt = gr.Textbox(label="Change it to…", value="green patterned wallpaper")
                        edit_go = gr.Button("Apply edit", variant="primary")
                    with gr.Column():
                        edit_marked = gr.Image(label="Selected area", interactive=False)
                        edit_out = gr.Image(label="Result", interactive=False)

            # ===== HISTORY
            with gr.Tab("History & review", id="history"):
                with gr.Row():
                    flt = gr.Radio(["all", "draft", "in_review", "approved", "rejected", "changes_requested"], value="all", label="Show")
                    refresh = gr.Button("Refresh", size="sm")
                hist_ids, hist_sel = gr.State([]), gr.State("")
                hist_gal = gr.Gallery(label="All renders (newest first)", columns=4, height=360, allow_preview=True, object_fit="cover")
                hist_info = gr.Markdown("Click a version to see its details.")
                with gr.Row():
                    h_author = gr.Textbox(label="Your name", scale=1)
                    h_text = gr.Textbox(label="Comment", scale=3)
                    h_status = gr.Dropdown(["(keep)", "approved", "rejected", "changes_requested", "draft"], value="(keep)", label="Set status", scale=1)
                    h_save = gr.Button("Save", variant="primary", scale=1)

                with gr.Accordion("Compare two versions · continuity", open=False):
                    with gr.Row():
                        cmp_a_btn = gr.Button("Use selected as A", size="sm")
                        cmp_b_btn = gr.Button("Use selected as B", size="sm")
                        cmp_go = gr.Button("Compare A and B", variant="primary", size="sm")
                        cont_go = gr.Button("Check continuity of all approved shots", size="sm")
                    cmp_msg = gr.Markdown("")
                    cmp_img = gr.Image(label="A (left) · B (right)", interactive=False)
                    cmp_md = gr.Markdown("")
                with gr.Accordion("Director sign-off (several reviewers)", open=False):
                    with gr.Row():
                        so_name = gr.Textbox(label="Reviewer", scale=2)
                        so_dec = gr.Dropdown(["approved", "changes_requested", "rejected"], value="approved", label="Decision", scale=2)
                        so_req = gr.Number(1, label="Approvals needed", precision=0, scale=1)
                    so_note = gr.Textbox(label="Note (optional)")
                    so_go = gr.Button("Record decision", variant="primary")
                    so_md = gr.Markdown("")

            # ===== PLAN
            with gr.Tab("Plan a set", id="plan"):
                gr.Markdown("Pick an example room, then add, move or remove furniture. You get safety and budget reports, camera shots, a 3D model you can "
                            "rotate, and files for Blender / Unreal. Then turn the layout into a sketch and render it.")
                with gr.Row():
                    with gr.Column(scale=4):
                        first = next((p for p in _layout_files() if p.stem == "detective_office"), None)
                        pick_layout = gr.Dropdown([p.stem for p in _layout_files()] + [CUSTOM], value=first.stem if first else None,
                                                  label="Example layouts")
                        with gr.Group():
                            gr.Markdown("**Edit the set**")
                            with gr.Row():
                                new_kind = gr.Dropdown(list(PROP_SIZES), value="chair", label="Add a prop", scale=3)
                                add_prop_btn = gr.Button("Add", scale=1)
                            prop_pick = gr.Dropdown([], label="Selected prop (then move or remove it)")
                            with gr.Row():
                                mv_l, mv_r = gr.Button("◀ left"), gr.Button("right ▶")
                                mv_u, mv_d = gr.Button("▲ back"), gr.Button("▼ front")
                                rm_btn = gr.Button("Remove")
                        with gr.Accordion("Advanced: the layout as text (for experts)", open=False):
                            gr.Markdown("This is the whole room written as data (JSON). You never need to edit it: the buttons above change it for you.")
                            layout_json = gr.Textbox(label="Layout JSON", lines=16, value=first.read_text() if first else "")
                        subject = gr.Textbox(label="Subject for medium/close shots (an object name, optional)")
                        with gr.Row():
                            plan_go = gr.Button("Plan", variant="primary")
                            n_dress = gr.Slider(1, 6, 3, step=1, label="Props to add")
                            dress_go = gr.Button("Add set dressing")
                        plan_msg = gr.Markdown("")
                        with gr.Row():
                            cam_pick = gr.Dropdown(SHOTS, value="wide_sw", label="Camera")
                            to_sketch = gr.Button("Make a sketch from this layout → Render", variant="secondary")
                    with gr.Column(scale=5):
                        model3d = gr.Model3D(label="3D preview (drag to rotate)", height=330)
                        plan_gal = gr.Gallery(label="Planned shots", columns=3, height=260, allow_preview=True, object_fit="contain")
                with gr.Row():
                    safety_md = gr.Markdown()
                    budget_md = gr.Markdown()
                plan_files = gr.File(label="Downloads: GLB, OBJ, MTL, Blender script", file_count="multiple", interactive=False)

            # ===== 3D & VIDEO
            with gr.Tab("3D & Video", id="threed"):
                gr.Markdown("Rotate your set in 3D and make videos. **A** builds a room that matches the render in **B** (or the layout in the *Plan a set* tab). "
                            "**B** turns any render into a 3D relief and a camera-move video.")
                threed_note = gr.Markdown("")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### A. Your room (matches the render in B)")
                        room_src = gr.Radio(["Match the render in B (recommended)", "Use the layout from Plan a set"], value="Match the render in B (recommended)", label="Build the room from")
                        hide_ceiling = gr.Checkbox(True, label="Hide the ceiling (so you can see inside)")
                        room3d_btn = gr.Button("Build 3D model", variant="primary")
                        room_model = gr.Model3D(label="Drag to rotate · scroll to zoom", height=360)
                        vid_kind = gr.Radio(["Walk through the room", "Dollhouse orbit"], value="Walk through the room", label="Video type")
                        vid_quality = gr.Radio(["Fast preview (blockout)", "AI photoreal (slow, may flicker)"],
                                               value="Fast preview (blockout)", label="Look")
                        with gr.Row():
                            vid_frames = gr.Slider(24, 150, 72, step=6, label="Frames")
                            vid_fps = gr.Slider(8, 30, 24, step=1, label="Frames per second")
                        room_vid_btn = gr.Button("Make video", variant="primary")
                        room_vid_msg = gr.Markdown("")
                        room_video = gr.Video(label="Video")
                    with gr.Column():
                        gr.Markdown("### B. From a render (2.5D)")
                        r_img = gr.Image(label="Render (use in the Render tab, or upload)", type="pil", sources=["upload"], height=280)
                        r3d_btn = gr.Button("Make 3D relief", variant="primary")
                        r_model = gr.Model3D(label="Drag to rotate (small turns look best)", height=330)
                        r_mode = gr.Radio(["Orbit (sway side to side)", "Dolly (push in)"], value="Orbit (sway side to side)", label="Camera move")
                        with gr.Row():
                            r_frames = gr.Slider(24, 120, 72, step=6, label="Frames")
                            r_amount = gr.Slider(0.01, 0.08, 0.03, step=0.005, label="Move size (small = safer)")
                        r_vid_btn = gr.Button("Make camera-move video", variant="primary")
                        r_msg = gr.Markdown("")
                        r_video = gr.Video(label="Video")

            with gr.Tab("Painted room", id="painted"):
                gr.Markdown("**Rotate your render as a 3D room.** The render is painted onto the room's geometry, as seen from the camera it was made with.  \n"
                            "① *Plan a set* → pick a layout → **Make a sketch from this layout → Render**  ② press **Render**  "
                            "③ click the result  ④ press the button below.")
                tex_btn = gr.Button("Paint the selected render onto the room", variant="primary", size="lg")
                tex_msg = gr.Markdown("")
                tex_model = gr.Model3D(label="Painted room: drag to rotate · scroll to zoom", height=480)

            with gr.Tab("Walk through", id="walk"):
                gr.Markdown("**Turn a sketch (or a render) into a 3D scene you can walk through and inspect element by element.**  \n"
                            "Sketch → AI render (uses the look chosen in the *Render* tab) → depth → each object cut out as its own solid → walk around in your browser.")
                with gr.Row():
                    with gr.Column(scale=4):
                        walk_src = gr.Image(label="Sketch, render or photo", type="pil", sources=["upload", "clipboard"], height=260)
                        walk_kind = gr.Radio(["Auto-detect (recommended)", "Sketch (render it first)", "Already a render / photo"], value="Auto-detect (recommended)", label="What is this picture?")
                        walk_auto = gr.Checkbox(True, label="Describe my picture automatically, so the 3D matches it (the Render tab's default 'detective office' is ignored)")
                        walk_sharp = gr.Checkbox(True, label="Sharpen the picture before building (clearer walk-through, a little slower)")
                        gr.Markdown("A photo or render is used as it is. A sketch is rendered first with the **Style / Mood** and **Advanced** settings from the Render tab, and a description of your own sketch.")
                        with gr.Accordion("3D settings", open=False):
                            w_far = gr.Slider(4, 30, 10, step=1, label="Depth of the scene (metres from nearest to farthest)")
                            w_fov = gr.Slider(45, 100, 65, step=1, label="Field of view of the picture (degrees)")
                            w_cell = gr.Dropdown([2, 3, 4, 6, 8], value=3, label="Mesh detail: pixels per cell (smaller = finer, heavier)")
                            w_solid = gr.Slider(0, 1, 0.6, step=0.05, label="Object solidity (0 = flat cut-outs, 1 = full estimated depth)")
                            w_max = gr.Slider(4, 30, 16, step=1, label="Most elements to cut out")
                            w_cut = gr.Slider(0.05, 0.6, 0.2, step=0.01, label="Gap filling (higher = fewer holes, more stretching)")
                        walk_go = gr.Button("Build walkable 3D", variant="primary", size="lg")
                        walk_msg = gr.Markdown("")
                        walk_render = gr.Image(label="Picture the 3D scene was built from", interactive=False, height=220)
                        walk_files = gr.File(label="Downloads: open the .html on your computer, or use the .glb in Blender / Unreal", file_count="multiple")
                    with gr.Column(scale=7):
                        walk_view = gr.HTML(label="Viewer")

            # ===== LEARN
            with gr.Tab("Learn from reviews", id="learn"):
                gr.Markdown("After you approve or reject renders, the studio learns which settings your team prefers.")
                learn_go = gr.Button("Learn from my reviews", variant="primary")
                learn_md = gr.Markdown("")
                learn_tbl = gr.Dataframe(headers=["setting", "value", "approval rate", "renders"], interactive=False)
                learn_apply = gr.Button("Use the top suggestion in Render")

            # ===== HELP
            with gr.Tab("How to use", id="help"):
                gr.Markdown("""
**Quick start:** *Render* tab → click an example sketch → pick a *Quick look* → press **Render**.

1. **Sketch.** Upload a drawing or photo of one, draw in the page, or generate a sample. Dark lines on light paper work best.
2. **Describe.** Pick a look, or type your own scene, style, mood, time and weather. The prompt box shows exactly what the model gets.
3. **Render.** Try 1 to 2 variations first. If it ignores your sketch, raise *strictness*; if it looks stiff, lower it.
4. **Review.** Click an image, then Approve, Reject or Needs changes. Everything is saved in *History*.
5. **Edit.** Send an image to *Edit region* and change one area.
6. **Plan.** Describe the room as JSON to get safety, budget, shots and a 3D model, then turn it into a sketch.
7. **Painted room.** Make the sketch from a layout, render it, then paint the render onto the 3D room and rotate it.
8. **Walk through.** Turn a sketch or render into a 3D scene you can walk through, with each object selectable and inspectable.
9. **Director.** Type changes in plain words, find the objects in a sketch, make new camera angles, compare moods, and collect several reviewers' sign-offs in History.
10. **3D & Video.** Rotate the room in 3D, make a walk-through or orbit video, or turn any render into a 3D relief and a camera-move video.

**Good to know:** safety checks are planning heuristics, not code compliance, and prices are placeholders.
If something fails, the message appears under the Render button; the full error is in the Colab/terminal log.
""")

        # ---------------- wiring
        prompt_inputs = [scene, script, style, mood, time_, weather, instr]
        for c in prompt_inputs:
            c.change(prompt_preview, prompt_inputs + [dir_state], prompt_box)
        preset.change(apply_preset, preset, [scene, style, mood, time_, weather])
        surprise_btn.click(surprise, None, [style, mood, time_, weather])
        home_gal.select(home_example, None, [sketch_in, scene, style, mood, time_, weather, tabs])
        demo.load(None, None, None, js=home.APPLY_THEME_JS)
        ex_gal.select(load_example, None, [sketch_in, scene, style, mood, time_, weather])
        sample_btn.click(sample_sketch, sample_style, [sketch_in, scene, style])
        use_pad.click(use_drawing, pad, sketch_in)
        go.click(do_render, [sketch_in] + prompt_inputs + [n, seed, strict, steps, guidance, model, max_side, link_state, dir_state],
                 [gal, cond_view, ids_state, status])
        gal.select(on_pick, ids_state, [sel_state, sel_info])
        approve.click(quick_review, [sel_state, gr.State("approved")], sel_info)
        reject.click(quick_review, [sel_state, gr.State("rejected")], sel_info)
        changes.click(quick_review, [sel_state, gr.State("changes_requested")], sel_info)
        to_edit.click(send_to_edit, sel_state, [edit_src, tabs])

        edit_src.select(add_point, [edit_src, pts_state], [pts_state, edit_marked, edit_msg])
        clear_btn.click(clear_pts, edit_src, [pts_state, edit_marked, edit_msg])
        edit_go.click(do_edit, [edit_src, pts_state, edit_prompt, mode, sel_state], [edit_out, edit_msg])

        refresh.click(refresh_history, flt, [hist_gal, hist_ids])
        flt.change(refresh_history, flt, [hist_gal, hist_ids])
        hist_gal.select(hist_pick, hist_ids, [hist_sel, hist_info])
        h_save.click(hist_act, [hist_sel, h_status, h_author, h_text], hist_info)

        pick_layout.change(load_layout, pick_layout, layout_json)
        layout_json.change(prop_names, [layout_json, prop_pick], prop_pick)
        _plan_out = [plan_gal, safety_md, budget_md, plan_files, model3d]
        add_prop_btn.click(add_prop, [layout_json, new_kind], [layout_json, plan_msg]).then(run_plan, [layout_json, subject], _plan_out)
        for _b, _dx, _dy in ((mv_l, -0.25, 0), (mv_r, 0.25, 0), (mv_u, 0, 0.25), (mv_d, 0, -0.25)):
            _b.click(move_prop, [layout_json, prop_pick, gr.State(_dx), gr.State(_dy)], [layout_json, plan_msg]).then(run_plan, [layout_json, subject], _plan_out)
        rm_btn.click(remove_prop, [layout_json, prop_pick], [layout_json, plan_msg]).then(run_plan, [layout_json, subject], _plan_out)
        plan_go.click(run_plan, [layout_json, subject], [plan_gal, safety_md, budget_md, plan_files, model3d])
        dress_go.click(add_dressing, [layout_json, n_dress], [layout_json, plan_msg])
        to_sketch.click(layout_to_sketch, [layout_json, cam_pick], [sketch_in, scene, style, tabs, link_state])
        tex_btn.click(texture_room, sel_state, [tex_model, tex_msg])

        dir_btn.click(director_apply, [dir_in, style, mood, time_, weather, dir_state], [style, mood, time_, weather, light_dd, angle_dd, dir_state, dir_md])
        dir_reset_btn.click(director_reset, None, [dir_state, light_dd, angle_dd, dir_md])
        light_dd.change(set_lighting, [light_dd, dir_state], dir_state)
        angle_dd.change(set_angle, [angle_dd, dir_state], dir_state)
        intel_btn.click(intel_run, [sketch_in, sel_state, intel_src, intel_add, dir_state], [dir_state, intel_md])
        ang_btn.click(angles_run, [ang_src, walk_src, sel_state, ang_pick], [ang_gal, ang_msg])
        mb_btn.click(mood_board, [sketch_in] + prompt_inputs + [mb_kind, seed, strict, steps, guidance, model, max_side, dir_state], [mb_gal, mb_msg])
        cmp_a_btn.click(cmp_set_a, hist_sel, [cmp_a, cmp_msg])
        cmp_b_btn.click(cmp_set_b, hist_sel, [cmp_b, cmp_msg])
        cmp_go.click(cmp_run, [cmp_a, cmp_b], [cmp_img, cmp_md])
        cont_go.click(cont_run, None, cmp_md)
        so_go.click(hist_signoff, [hist_sel, so_name, so_dec, so_note, so_req], so_md)
        to_walk.click(send_to_walk, sel_state, [walk_src, walk_kind, tabs])
        walk_go.click(make_walk, [walk_src, walk_kind] + prompt_inputs + [seed, strict, steps, guidance, model, max_side, w_far, w_fov, w_cell, w_solid, w_max, w_cut, dir_state, walk_auto, walk_sharp],
                      [walk_view, walk_render, walk_files, walk_msg])
        to_3d.click(send_to_3d, sel_state, [r_img, tabs, layout_json, threed_note])
        room3d_btn.click(make_room_3d, [layout_json, hide_ceiling, room_src, r_img], [room_model, layout_json, threed_note])
        room_vid_btn.click(make_room_video, [layout_json, vid_kind, vid_quality, vid_frames, vid_fps], [room_video, room_vid_msg])
        r3d_btn.click(make_relief_3d, r_img, [r_model, r_msg])
        r_vid_btn.click(make_relief_video, [r_img, r_mode, r_frames, r_amount], [r_video, r_msg])

        learn_go.click(learn_refresh, scene, [learn_tbl, learn_md, recs_state])
        learn_apply.click(apply_rec, recs_state, [style, mood, time_, weather, tabs])
    if preload:
        get_renderer(default_model)  # download + load now, so the first Render is quick
    demo.setd_launch = launch_opts  # app.py passes these to launch()
    return demo
