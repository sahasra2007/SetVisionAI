"""Home page pieces: navigation bar, hero with a before/after slider, feature cards, and the light/dark theme.

All plain HTML + CSS with tiny inline handlers (Gradio does not run <script> tags inside gr.HTML):
  * theme switch: toggles the `dark` class Gradio already uses and remembers the choice in localStorage
  * links and cards: click the matching Gradio tab, so the page works like a normal site
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TOGGLE_JS = ("var d=document.body.classList.toggle('dark');"
             "try{localStorage.setItem('setd-theme',d?'dark':'light')}catch(e){}")
APPLY_THEME_JS = ("() => { try { const t = localStorage.getItem('setd-theme'); "
                  "document.body.classList.toggle('dark', t !== 'light'); } catch (e) { document.body.classList.add('dark'); } }")


def go(label: str) -> str:
    """Inline JS: open the Gradio tab whose title contains `label`."""
    return ("var t=Array.prototype.slice.call(document.querySelectorAll('button[role=tab]'))"
            f".filter(function(b){{return b.textContent.indexOf('{label}')>-1}})[0];"
            "if(t){t.click();window.scrollTo(0,0)}")


MENU = [("Home", "Home"), ("Create", "Render"), ("Director", "Director"), ("Edit", "Edit"), ("Plan", "Plan"),
        ("3D & Video", "3D"), ("Walk through", "Walk through"), ("History", "History"), ("Help", "How to")]
# (title, text, tab to open): shown as callouts around the main picture, like the annotated board
FEATURES = [
    ("Sketch to render", "Upload or draw a sketch, pick a look, get photorealistic previews.", "Render"),
    ("Director's chair", "Describe the mood in plain words; lighting and angle follow.", "Director"),
    ("Edit one region", "Select part of a render and change only that: wallpaper, a lamp.", "Edit"),
    ("Plan, safety, budget", "Camera shots, safety checks, a budget, Blender and Unreal files.", "Plan"),
    ("Painted 3D room", "Project a render onto the room's geometry and rotate the set.", "Painted"),
    ("3D & video", "Dollhouse orbits and fly-throughs, as a quick preview or AI-rendered.", "3D"),
    ("Walk through", "Turn a sketch or photo into a walkable 3D scene, W A S D.", "Walk through"),
    ("Review and learn", "Approve or reject renders; the studio learns what you like.", "Learn"),
]
STEPS = [("1", "Sketch", "Draw, upload, or generate a room sketch."), ("2", "Describe", "Choose a look: style, mood, time of day, weather."),
         ("3", "Render and refine", "Review, edit a region, then rotate it in 3D.")]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500;1,600&family=Inter:wght@400;500;600&display=swap');
:root{--s-bg:#ece8e1;--s-panel:#f8f6f1;--s-text:#1f1d1a;--s-muted:#6a655d;--s-line:#d8d3c9;--s-ink:#2b2825;--s-on-ink:#f4f1ea;
 --s-soft:#e2ddd3;--s-dot:#d3cec3;--s-shadow:0 14px 34px rgba(30,27,22,.12);--s-serif:'Cormorant Garamond','Playfair Display',Georgia,serif}
.dark{--s-bg:#000;--s-panel:#000;--s-text:#ece8df;--s-muted:#a39d92;--s-line:#2a2a2a;--s-ink:#ece8df;--s-on-ink:#000;
 --s-soft:#161616;--s-dot:#1a1a1a;--s-shadow:0 14px 34px rgba(0,0,0,.7)}
body.dark,.dark,.dark .gradio-container{--body-background-fill:#000 !important;--background-fill-primary:#000 !important;--background-fill-secondary:#0a0a0a !important;
 --block-background-fill:#000 !important;--panel-background-fill:#000 !important;--input-background-fill:#0a0a0a !important;--input-background-fill-focus:#0a0a0a !important;
 --block-border-color:#262626 !important;--border-color-primary:#262626 !important;--block-label-background-fill:#111 !important;
 --block-title-background-fill:#111 !important;--button-secondary-background-fill:#111 !important;--button-secondary-background-fill-hover:#1c1c1c !important;
 --table-even-background-fill:#000 !important;--table-odd-background-fill:#0a0a0a !important;--color-accent-soft:#161616 !important;
 --neutral-700:#262626 !important;--neutral-800:#111 !important;--neutral-900:#0a0a0a !important;--neutral-950:#000 !important}
body.dark{background:#000 !important}
.gradio-container{max-width:1280px !important;margin:auto;background:var(--s-bg) !important;font-family:'Inter',system-ui,sans-serif}

/* Gradio's own tab bar is replaced by the top menu: keep it off-screen so every tab still exists and can be opened */
.gradio-container .tab-wrapper,.gradio-container .tab-nav,.gradio-container .tab-container,.gradio-container div[role=tablist]{
 position:absolute !important;left:-30000px !important;width:30000px !important;height:1px !important;overflow:hidden !important;opacity:0 !important;pointer-events:none !important}

/* neutral buttons and tabs everywhere in the app, with a small zoom on hover */
.gradio-container button.primary,.gradio-container .primary{background:var(--s-ink) !important;color:var(--s-on-ink) !important;border:0 !important}
.gradio-container button.secondary{border-color:var(--s-line) !important}
.gradio-container button.lg,.gradio-container button.md,.gradio-container button.sm{transition:transform .18s ease,box-shadow .18s ease}
.gradio-container button.lg:hover,.gradio-container button.md:hover,.gradio-container button.sm:hover{transform:scale(1.03);box-shadow:var(--s-shadow)}
.gradio-container .thumbnail-item{transition:transform .25s ease}
.gradio-container .thumbnail-item:hover{transform:scale(1.04);z-index:2}
.gradio-container button[role=tab]{transition:transform .15s ease}
.gradio-container button[role=tab]:hover{transform:scale(1.04)}
.gradio-container button[role=tab].selected{color:var(--s-text) !important;border-color:var(--s-ink) !important}
.gradio-container input[type=range]{accent-color:var(--s-ink)}

/* floating pill menu: hidden until the mouse goes to the top edge of the page */
.sntrig{position:fixed;top:0;left:0;right:0;height:22px;z-index:60;display:flex;justify-content:center;cursor:pointer}
.sntrig span{margin-top:0;padding:2px 18px 3px;border-radius:0 0 12px 12px;background:var(--s-soft);color:var(--s-muted);font-size:.66rem;letter-spacing:.3em;text-transform:uppercase;transition:opacity .25s}
.snav{position:fixed;top:12px;left:50%;z-index:61;width:min(1080px,calc(100% - 24px));display:flex;align-items:center;gap:14px;padding:8px 10px 8px 18px;
 background:rgba(8,8,8,.92);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
 border:1px solid var(--s-line);border-radius:999px;box-shadow:var(--s-shadow);
 transform:translate(-50%,-150%);opacity:0;pointer-events:none;transition:transform .35s cubic-bezier(.2,.7,.2,1),opacity .25s}
.sntrig:hover+.snav,.snav:hover,.snav.open{transform:translate(-50%,0);opacity:1;pointer-events:auto}
.sntrig:hover span{opacity:0}
body:not(.dark) .snav{background:rgba(248,246,241,.92)}
.snavgap{height:34px}
.gradio-container footer,footer{display:none !important}
.sbrand{display:flex;align-items:center;gap:9px;font-family:var(--s-serif);font-style:italic;font-weight:600;font-size:1.3rem;color:var(--s-text);white-space:nowrap}
.slogo{background:var(--s-ink);color:var(--s-on-ink);border-radius:50%;width:28px;height:28px;display:inline-flex;align-items:center;justify-content:center;
 font-family:'Inter',sans-serif;font-style:normal;font-weight:600;font-size:.7rem}
.smenu{display:flex;gap:2px;flex:1;flex-wrap:nowrap;justify-content:center}
.smenu button{background:none;border:0;color:var(--s-text);font-weight:500;padding:7px 12px;border-radius:999px;cursor:pointer;font-size:.88rem;white-space:nowrap;
 transition:transform .18s ease,background .18s ease}
.smenu button:hover{background:var(--s-soft);transform:scale(1.07)}
.sright{display:flex;align-items:center;gap:8px}
.sthemebtn{width:34px;height:34px;border-radius:50%;border:1px solid var(--s-line);background:var(--s-panel);cursor:pointer;font-size:1rem;transition:transform .18s ease}
.sthemebtn:hover{transform:scale(1.12)}
.sthemebtn .m{display:none}.dark .sthemebtn .m{display:inline}.dark .sthemebtn .s{display:none}
.spill{background:var(--s-ink);color:var(--s-on-ink);border:0;border-radius:999px;padding:11px 26px;font-weight:500;font-size:.95rem;cursor:pointer;
 letter-spacing:.01em;white-space:nowrap;transition:transform .2s ease,box-shadow .2s ease}
.spill:hover{transform:scale(1.06);box-shadow:var(--s-shadow)}
.snav .spill{padding:9px 18px;font-size:.85rem}
@media(max-width:980px){.snav{border-radius:22px}.smenu{flex-wrap:wrap}.snav .spill{display:none}}

/* hero: title and button, then the annotated board with the features around it */
.shero{position:relative;padding:0 0 44px;text-align:center;background:transparent}
.shero>*{position:relative;z-index:1}
/* intro: film-set photo as the background, the board fades in at the centre, then the name rises over it */
.sstage{position:relative;width:100vw;margin-left:calc(50% - 50vw);height:min(88vh,820px);min-height:520px;overflow:hidden;border-radius:0;background:#000}
html,body{overflow-x:hidden}
.sstage-bg{position:absolute;inset:-3%;background:var(--setpic) center 40%/cover;animation:ssDrift 26s ease-in-out infinite alternate}
.sstage-shade{position:absolute;inset:0;background:radial-gradient(ellipse at 50% 50%,rgba(0,0,0,.30) 0%,rgba(0,0,0,.72) 70%,#000 100%),linear-gradient(180deg,rgba(0,0,0,.55),transparent 25%,transparent 70%,#000)}
.sintro-board{position:absolute;left:50%;top:50%;width:min(64%,780px);aspect-ratio:736/476;border:1px solid var(--s-ink);border-radius:4px;
 background:var(--board) center/cover;box-shadow:0 30px 80px rgba(0,0,0,.8);opacity:0;transform:translate(-50%,-46%) scale(.92);
 animation:sbIn 1.5s cubic-bezier(.2,.7,.2,1) .5s forwards,sbBack 1.4s ease 3.4s forwards}
.sintro-text{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0 24px}
.sintro-text>*{opacity:0;animation:stRise 1.1s cubic-bezier(.2,.7,.2,1) both}
.sintro-text .skick{animation-delay:3.7s}
.sintro-text h1{animation-delay:3.9s}
.sintro-text .sdesc{animation-delay:4.4s}
.sintro-text .spill{animation-delay:4.7s}
.sintro-text h1,.sintro-text .sdesc,.sintro-text .skick{text-shadow:0 2px 18px rgba(0,0,0,.9)}
.shero .sintro-text .sdesc,.shero .sintro-text .skick{color:#e3ded3 !important}
@keyframes sbIn{from{opacity:0;transform:translate(-50%,-46%) scale(.92)}to{opacity:1;transform:translate(-50%,-50%) scale(1)}}
@keyframes sbBack{to{opacity:.06;transform:translate(-50%,-50%) scale(1.07);filter:blur(2px)}}
@keyframes stRise{from{opacity:0;transform:translateY(34px)}to{opacity:1;transform:none}}
@keyframes ssDrift{from{transform:scale(1)}to{transform:scale(1.09) translateX(-1.5%)}}
@media(prefers-reduced-motion:reduce){.sstage-bg{animation:none}.sintro-board{animation:none;opacity:.06;transform:translate(-50%,-50%) scale(1.07)}.sintro-text>*{animation:none;opacity:1}}

.skick{font-size:.72rem;letter-spacing:.32em;text-transform:uppercase;color:var(--s-muted)}
.shero h1{font-family:var(--s-serif);font-style:italic;font-weight:500;font-size:clamp(3rem,8vw,6rem);margin:6px 0 4px;color:var(--s-text) !important;line-height:1;letter-spacing:-.01em}
.shero h1 b{font-style:normal;font-weight:600}
.shero .sdesc{max-width:640px;margin:10px auto 24px;color:var(--s-muted) !important;font-size:1rem;line-height:1.65}
.sboard{padding:0 28px;display:grid;grid-template-columns:minmax(230px,1fr) minmax(420px,2.3fr) minmax(230px,1fr);gap:52px;align-items:center;margin-top:40px;text-align:left}
.scol{display:flex;flex-direction:column;gap:18px}
.sframe{position:relative;aspect-ratio:736/476;border:1px solid var(--s-ink);border-radius:6px;overflow:hidden;background:#fff;box-shadow:var(--s-shadow)}
.sframe i{display:block;width:100%;height:100%;background:var(--board) center/cover;transition:transform 1.1s cubic-bezier(.2,.7,.2,1)}
.sframe:hover i{transform:scale(1.07)}
.scard{position:relative;background:color-mix(in srgb,var(--s-panel) 92%,transparent);border:1px solid var(--s-ink);border-radius:4px;padding:11px 14px;cursor:pointer;
 transition:transform .2s ease,box-shadow .2s ease,background .2s ease}
.scard:hover{transform:scale(1.045);box-shadow:var(--s-shadow);background:var(--s-panel);z-index:3}
.scard .no{font-size:.66rem;letter-spacing:.2em;color:var(--s-muted)}
.scard h3{margin:2px 0 3px;font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;font-weight:600;color:var(--s-text) !important}
.scard p{margin:0;color:var(--s-muted) !important;font-size:.82rem;line-height:1.45}
.scard .more{display:inline-block;margin-top:6px;color:var(--s-text);font-weight:500;font-size:.78rem}
/* thin connector lines from each card toward the picture, like the board */
.scard:after{content:"";position:absolute;top:50%;width:52px;height:1px;background:var(--s-ink)}
.scard:before{content:"";position:absolute;top:50%;width:5px;height:5px;margin-top:-2px;border-radius:50%;background:var(--s-ink)}
.scol.l .scard:after{right:-53px}.scol.l .scard:before{right:-56px}
.scol.r .scard:after{left:-53px}.scol.r .scard:before{left:-56px}
@media(max-width:1050px){.sboard{grid-template-columns:1fr;gap:18px}.sframe{order:-1}.scol{display:grid;grid-template-columns:1fr 1fr}
 .scard:after,.scard:before{display:none}}
@media(max-width:560px){.scol{grid-template-columns:1fr}}

/* before / after slider */
.sapp{margin:44px auto 0;max-width:820px;background:var(--s-panel);border:1px solid var(--s-line);border-radius:18px;
 box-shadow:var(--s-shadow);overflow:hidden;text-align:left}
.sapp-head{display:flex;align-items:center;gap:12px;padding:10px 16px;border-bottom:1px solid var(--s-line);font-size:.85rem;color:var(--s-muted)}
.sdots span{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:5px;background:var(--s-line)}
.sapp-head b{color:var(--s-text)}
.spills{margin-left:auto;display:flex;gap:6px}
.spills span{padding:3px 13px;border-radius:999px;border:1px solid var(--s-line)}
.spills .on{background:var(--s-ink);color:var(--s-on-ink);border-color:var(--s-ink)}
.sba{position:relative;line-height:0;user-select:none;-webkit-user-select:none;overflow:hidden}
.sba img{width:100%;display:block;margin:0 !important}
.sba-top{position:absolute;top:0;left:0;right:0;bottom:0;clip-path:inset(0 50% 0 0);-webkit-clip-path:inset(0 50% 0 0)}
.sba input{position:absolute;top:0;left:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0}
.sba-line{position:absolute;top:0;bottom:0;width:3px;left:50%;background:#fff;box-shadow:0 0 8px rgba(0,0,0,.5);pointer-events:none}
.sba-tag{position:absolute;right:14px;bottom:14px;background:var(--s-panel);color:var(--s-text);padding:6px 14px;border-radius:999px;
 font-size:.8rem;font-weight:600;line-height:1.2;box-shadow:var(--s-shadow);pointer-events:none}
.sba-l,.sba-r{position:absolute;top:12px;font-size:.75rem;font-weight:600;line-height:1;color:#fff;background:rgba(0,0,0,.55);padding:5px 10px;border-radius:999px;pointer-events:none}
.sba-l{left:12px}.sba-r{right:12px}

.ssec{font-family:var(--s-serif);font-style:italic;font-size:2rem;font-weight:500;margin:34px 0 2px;color:var(--s-text)}
.ssub{color:var(--s-muted);margin-bottom:12px}
.ssteps{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0 6px}
.sstep{flex:1;min-width:220px;display:flex;gap:12px;align-items:flex-start;background:var(--s-panel);border:1px solid var(--s-line);border-radius:14px;padding:16px;
 transition:transform .2s ease,box-shadow .2s ease}
.sstep:hover{transform:scale(1.03);box-shadow:var(--s-shadow)}
.sstep .n{background:var(--s-ink);color:var(--s-on-ink);border-radius:50%;width:32px;height:32px;display:flex;align-items:center;justify-content:center;font-weight:600;flex:none}
.sstep b{color:var(--s-text)}.sstep span{color:var(--s-muted);display:block;font-size:.92rem}
.sfoot{color:var(--s-muted);font-size:.85rem;text-align:center;margin:22px 0 8px}
.step{font-weight:600;letter-spacing:.02em}
#status{border-radius:10px;padding:6px 12px}
"""


def _b64(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def hero_images(examples_dir: Path, size=(704, 470)) -> tuple[str, str]:
    """(sketch, room) as data URIs: one camera on an example layout, drawn as a hand-style sketch and as a 3D blockout.
    The camera with the most visible structure (without being cluttered) is chosen."""
    try:
        from .camera import rasterize, standard_shots
        from .geometry3d import build_meshes
        from .layout import Layout
        from .synth import random_camera, sketch_from_layout

        lay = Layout.load(examples_dir / "layouts" / "noir_office.json")
        rng = np.random.default_rng(3)
        cams = standard_shots(lay)[:3] + [random_camera(lay, rng) for _ in range(6)]
        meshes = build_meshes(lay)
        best, best_score = cams[0], -1.0
        for cam in cams:
            density = float((rasterize(meshes, cam, (264, 176)).lines()[:, :, 0] > 0).mean())
            score = density if density < 0.13 else 0.13 - (density - 0.13)  # lots of lines, but not a scribble
            if score > best_score:
                best, best_score = cam, score
        sk, room, _ = sketch_from_layout(lay, best, size, np.random.default_rng(3))
        return _b64(ImageOps.invert(sk.convert("L"))), _b64(room)
    except Exception:  # noqa: BLE001  (never let a decorative image break the app)
        blank = Image.new("RGB", size, (235, 232, 224))
        return _b64(blank), _b64(blank)


_BOARD_CACHE: dict = {}


def board_uri() -> str:
    """The main picture (annotated set-design board) as a data URI; empty string if the file is missing."""
    if "u" not in _BOARD_CACHE:
        p = Path(__file__).resolve().parent / "assets" / "board.jpg"
        try:
            _BOARD_CACHE["u"] = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
        except OSError:
            _BOARD_CACHE["u"] = ""
    return _BOARD_CACHE["u"]


def set_uri() -> str:
    """The film-set photo (intro background) as a data URI; empty string if the file is missing."""
    if "s" not in _BOARD_CACHE:
        p = Path(__file__).resolve().parent / "assets" / "set.jpg"
        try:
            _BOARD_CACHE["s"] = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
        except OSError:
            _BOARD_CACHE["s"] = ""
    return _BOARD_CACHE["s"]


def navbar_html() -> str:
    links = "".join(f"<button onclick=\"{go(target)}\">{label}</button>" for label, target in MENU)
    return ("<div class='snavgap'></div>"
            "<div class='sntrig' onclick=\"this.nextElementSibling.classList.toggle('open')\"><span>Menu</span></div>"
            "<div class='snav'><div class='sbrand'><span class='slogo'>SV</span>SetVisionAI</div>"
            f"<div class='smenu'>{links}</div><div class='sright'>"
            f"<button class='sthemebtn' title='Light / dark' onclick=\"{TOGGLE_JS}\"><span class='s'>☀️</span><span class='m'>🌙</span></button>"
            f"<button class='spill' onclick=\"{go('Render')}\">Create your design &nbsp;→</button></div></div>")


def _card(i: int, title: str, text: str, tab: str) -> str:
    return (f"<div class='scard' onclick=\"{go(tab)}\"><div class='no'>{i:02d}</div><h3>{title}</h3><p>{text}</p>"
            "<span class='more'>Open &nbsp;→</span></div>")


def hero_html(sketch_uri: str, room_uri: str) -> str:
    slide = ("this.parentNode.querySelector('.sba-top').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)';"
             "this.parentNode.querySelector('.sba-top').style.webkitClipPath='inset(0 '+(100-this.value)+'% 0 0)';"
             "this.parentNode.querySelector('.sba-line').style.left=this.value+'%'")
    cards = [_card(i + 1, *f) for i, f in enumerate(FEATURES)]
    half = (len(cards) + 1) // 2
    left, right = "".join(cards[:half]), "".join(cards[half:])
    board = board_uri()
    return f"""
<div class='shero' style="--board:url('{board}');--setpic:url('{set_uri()}')">
  <div class='sstage'>
    <div class='sstage-bg'></div><div class='sstage-shade'></div>
    <div class='sintro-board'></div>
    <div class='sintro-text'>
      <div class='skick'>AI set design studio</div>
      <h1><b>Set</b>Vision<b>AI</b></h1>
      <p class='sdesc'>Turn room sketches into photorealistic previews. Plan the layout, check safety and budget, rotate the set in 3D,
         make walk-through videos, and review everything with your team, all in one place.</p>
      <button class='spill' onclick="{go('Render')}">Create your design &nbsp;→</button>
    </div>
  </div>
  <div class='sboard'>
    <div class='scol l'>{left}</div>
    <div class='sframe'><i></i></div>
    <div class='scol r'>{right}</div>
  </div>
  <div class='sapp'>
    <div class='sapp-head'><span class='sdots'><span></span><span></span><span></span></span><b>SetVisionAI</b><span>Noir office</span>
      <span class='spills'><span class='on'>Sketch</span><span>3D room</span></span></div>
    <div class='sba'>
      <img src='{room_uri}' alt='3D room'>
      <div class='sba-top'><img src='{sketch_uri}' alt='sketch'></div>
      <span class='sba-l'>Sketch</span><span class='sba-r'>3D room</span>
      <div class='sba-line'></div>
      <input type='range' min='0' max='100' value='50' aria-label='Move to reveal' oninput="{slide}">
      <span class='sba-tag'>◀ Move to reveal ▶</span>
    </div>
  </div>
</div>"""


def features_html() -> str:
    steps = "".join(f"<div class='sstep'><div class='n'>{n}</div><div><b>{t}</b><span>{d}</span></div></div>" for n, t, d in STEPS)
    return f"<div class='ssec'>How it works</div><div class='ssteps'>{steps}</div>"


def footer_html() -> str:
    return ("<div class='sfoot'>Safety checks are planning heuristics, not code compliance, and prices are placeholders. "
            "Renders are AI-generated previews, not construction drawings.</div>")
