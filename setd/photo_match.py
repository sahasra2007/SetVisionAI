"""Make the walk-through MATCH the picture the user gave, and keep it sharp.

Why this module exists
  * Before, every upload (even a colour photo) was treated as a sketch and re-rendered from the Render tab's Scene text
    (default "detective office"), so every input came out as the same room. Now a real photo/render is used as it is,
    and a sketch is rendered from a description of THAT sketch.
  * Before, the picture was only 512 px wide and was stretched over the 3D mesh, so it looked pixelated. Now the
    texture is upscaled (Swin2SR when it can load, Lanczos + sharpening otherwise) and the depth is snapped to the
    picture's edges, so object outlines are crisp.

Heavy models (BLIP captions, CLIP room type, Swin2SR) are loaded only when used; every function falls back quietly,
so nothing here can stop the walk-through from being built.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image, ImageFilter

_M: dict = {}

ROOM_TYPES = [
    "living room", "bedroom", "kitchen", "dining room", "bathroom", "office", "study with bookshelves", "hallway",
    "corridor", "lobby", "library", "classroom", "cafe", "restaurant", "bar", "shop", "warehouse", "garage",
    "attic", "basement", "workshop", "theatre stage", "church interior", "laboratory", "hotel room", "loft apartment",
    "house exterior", "street", "garden", "courtyard",
]


# ----------------------------------------------------------------------------- sketch or photo?
def looks_like_sketch(img: Image.Image) -> bool:
    """True for ink-on-paper drawings (mostly one light or dark tone, almost no colour); False for photos / renders.
    Needs numpy only, so it is tested without models."""
    small = img.convert("RGB")
    small.thumbnail((256, 256))
    rgb = np.asarray(small).astype(np.float32)
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = float(hsv[..., 1].mean()) / 255.0
    g = rgb.mean(-1)
    bg = float(np.median(g))
    paper = abs(g - bg) < 28                      # pixels close to the main paper tone
    paper_frac = float(paper.mean())
    # a photo has colour and/or tones spread over the whole frame; a drawing is mostly paper with thin strokes
    return bool(sat < 0.14 and paper_frac > 0.70)


# ----------------------------------------------------------------------------- describe the picture
_NOISE = re.compile(r"\b(a |an )?(black and white |pencil |line |ink |hand[- ]drawn |hand drawn )?"
                    r"(drawing|sketch|sketched|illustration|painting|photo|picture|image|photograph)( of| showing)?\b", re.I)


def _clean_caption(text: str) -> str:
    t = _NOISE.sub("", text or "")
    t = re.sub(r"\b(black and white|monochrome|arafed|araffe)\b", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" ,.")
    return t


def room_type(img: Image.Image) -> str:
    """CLIP zero-shot: 'living room', 'kitchen', ... ('' if CLIP is unavailable or unsure)."""
    try:
        from transformers import pipeline

        if "clip" not in _M:
            _M["clip"] = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
        res = _M["clip"](img.convert("RGB"), candidate_labels=ROOM_TYPES, hypothesis_template="a photo of a {}")
        return res[0]["label"] if res and res[0]["score"] >= 0.25 else ""
    except Exception as e:  # noqa: BLE001
        print(f"[photo_match] room type unavailable ({type(e).__name__}: {e})")
        return ""


def describe(img: Image.Image) -> str:
    """A short phrase for the render prompt that says what THIS picture shows, e.g.
    'living room, a couch and a table in front of a window'. '' when no model could load."""
    cap = ""
    try:
        from transformers import pipeline

        if "blip" not in _M:
            _M["blip"] = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
        small = img.convert("RGB")
        small.thumbnail((512, 512))
        out = _M["blip"](small, max_new_tokens=40)
        cap = _clean_caption(out[0]["generated_text"]) if out else ""
    except Exception as e:  # noqa: BLE001
        print(f"[photo_match] caption unavailable ({type(e).__name__}: {e})")
    room = room_type(img)
    parts = [p for p in (room, cap) if p]
    if room and cap and room.split()[0] in cap.lower():
        parts = [cap]                              # the caption already says it
    return ", ".join(parts)


def scene_text(user_scene: str, auto: str, default_scene: str = "detective office") -> str:
    """Combine what the user typed with what the picture shows. The untouched default text is dropped, because it is
    the reason every input used to come out as the same room."""
    typed = (user_scene or "").strip()
    if typed.lower() == default_scene.lower():
        typed = ""
    if typed and auto:
        return f"{typed}, {auto}"
    return typed or auto or "interior room"


# ----------------------------------------------------------------------------- sharpness
def _swin2sr(img: Image.Image) -> Image.Image:
    import torch
    from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor

    if "sr" not in _M:
        name = "caidas/swin2SR-classical-sr-x2-64"
        _M["sr_proc"] = Swin2SRImageProcessor.from_pretrained(name)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _M["sr"] = Swin2SRForImageSuperResolution.from_pretrained(name).to(dev).eval()
        _M["sr_dev"] = dev
    w, h = img.size
    inputs = _M["sr_proc"](img.convert("RGB"), return_tensors="pt")
    inputs = {k: v.to(_M["sr_dev"]) for k, v in inputs.items()}
    with torch.no_grad():
        out = _M["sr"](**inputs).reconstruction
    arr = out.squeeze().float().clamp_(0, 1).cpu().numpy()
    arr = (np.moveaxis(arr, 0, -1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr[: h * 2, : w * 2])   # the processor pads to a multiple of 8: crop back


def sharpen_texture(img: Image.Image, target: int = 1536, use_model: bool = True) -> Image.Image:
    """Texture for the 3D scene: at least `target` px on the long side, with crisp detail.
    Tries a 2x super-resolution network first, then plain Lanczos; always ends with a gentle unsharp mask."""
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) >= target:
        return img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    out = None
    if use_model and max(w, h) * 2 <= 2600:
        try:
            out = _swin2sr(img)
        except Exception as e:  # noqa: BLE001  (no model, no network, out of memory ...)
            print(f"[photo_match] super-resolution unavailable ({type(e).__name__}: {e}); using Lanczos")
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    if out is None:
        out = img
    s = target / float(max(out.size))
    if s > 1.0 or max(out.size) > target * 1.34:
        out = out.resize((max(8, round(out.width * s)), max(8, round(out.height * s))), Image.LANCZOS)
    return out.filter(ImageFilter.UnsharpMask(radius=1.4, percent=70, threshold=2))


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Edge-aware smoothing of `src` (depth, 0..1) that follows the edges of `guide` (grey picture, 0..1).
    Depth models give soft, blocky edges; this snaps them to the real object outlines."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k)  # noqa: E731
    I, p = guide.astype(np.float32), src.astype(np.float32)
    mI, mp = mean(I), mean(p)
    cov = mean(I * p) - mI * mp
    var = mean(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def refine_depth(img: Image.Image, depth: np.ndarray) -> np.ndarray:
    """depth (any size, 1 = near) -> same range at the picture's size with outlines that follow the picture."""
    w, h = img.size
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = max(4, int(round(max(w, h) / 90)))
    out = guided_filter(g, d, radius=r, eps=2e-3)
    out = np.clip(out, 0.0, 1.0)
    return ((out - out.min()) / max(float(out.max() - out.min()), 1e-6)).astype(np.float32)
