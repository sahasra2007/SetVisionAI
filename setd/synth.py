"""Synthetic rooms: random (but sensible) layouts -> hand-drawn-style sketches + shaded renders + captions.

No downloads needed. The 'ground truth' image is a flat-shaded blockout (not a photo), so this dataset is
for checking that a model FOLLOWS the sketch (layout fidelity) and matches the caption, and for demos.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .camera import Camera, rasterize, standard_shots
from .dressing import Prop, _p, auto_place, suggest
from .geometry3d import build_meshes
from .layout import Layout, Opening
from .presets import STYLES, TIMES
from .sketch import augment_sketch, clean_hand_style

WALLS_M = ["plaster_paint", "wallpaper", "wood_paneling", "brick_veneer", "concrete"]
FLOORS_M = ["hardwood", "carpet", "tile", "concrete_floor"]
ANY = ("any",)

CORE: dict[str, list[Prop]] = {
    "office": [_p("desk", "desk", (1.6, 0.8, 0.75), "wall", ANY), _p("office chair", "chair", (0.5, 0.5, 0.9), "center", ANY),
               _p("shelf", "shelf", (1.2, 0.4, 1.9), "wall", ANY), _p("cabinet", "cabinet", (0.5, 0.6, 1.3), "wall", ANY),
               _p("books", "books", (0.3, 0.22, 0.14), "on:desk", ANY), _p("desk lamp", "lamp", (0.2, 0.2, 0.45), "on:desk", ANY),
               _p("bin", "bin", (0.3, 0.3, 0.35), "corner", ANY)],
    "living_room": [_p("sofa", "sofa", (2.0, 0.9, 0.8), "wall", ANY), _p("coffee table", "table", (1.0, 0.6, 0.45), "center", ANY),
                    _p("armchair", "armchair", (0.8, 0.8, 0.9), "corner", ANY), _p("shelf", "shelf", (1.2, 0.4, 1.9), "wall", ANY),
                    _p("floor lamp", "lamp", (0.3, 0.3, 1.6), "corner", ANY), _p("vase", "vase", (0.14, 0.14, 0.32), "on:table", ANY),
                    _p("plant", "plant", (0.5, 0.5, 1.1), "corner", ANY)],
    "bedroom": [_p("bed", "bed", (2.0, 1.6, 0.5), "wall", ANY), _p("wardrobe", "cabinet", (1.2, 0.6, 2.0), "wall", ANY),
                _p("nightstand", "sidetable", (0.5, 0.4, 0.55), "corner", ANY), _p("armchair", "armchair", (0.8, 0.8, 0.9), "corner", ANY),
                _p("rug", "rug", (2.2, 1.6, 0.02), "center", ANY), _p("bin", "bin", (0.3, 0.3, 0.35), "corner", ANY)],
    "kitchen": [_p("table", "table", (1.6, 0.9, 0.76), "center", ANY), _p("counter", "cabinet", (2.4, 0.6, 0.9), "wall", ANY),
                _p("fridge", "cabinet", (0.7, 0.7, 1.8), "corner", ANY), _p("chair", "chair", (0.45, 0.45, 0.9), "wall", ANY),
                _p("vase", "vase", (0.14, 0.14, 0.32), "on:table", ANY), _p("shelf", "shelf", (1.0, 0.3, 1.6), "wall", ANY)],
    "corridor": [_p("console", "console", (1.2, 0.3, 0.9), "wall", ANY), _p("crate", "crate", (0.8, 0.6, 0.6), "corner", ANY),
                 _p("bench", "bench", (1.4, 0.4, 0.45), "wall", ANY), _p("plant", "plant", (0.5, 0.5, 1.1), "corner", ANY)],
}
COMMON = [_p("picture", "picture", (0.9, 0.04, 0.65), "wall", ANY, z=1.4, material="wood"),
          _p("pendant", "pendant", (0.5, 0.5, 0.7), "center", ANY, z=2.0, material="fabric"),
          _p("picture 2", "picture2", (0.6, 0.04, 0.8), "wall", ANY, z=1.3, material="wood")]


def random_layout(rng: np.random.Generator, style: str | None = None, room: str | None = None) -> Layout:
    room = room or str(rng.choice(list(CORE)))
    style = style or str(rng.choice(list(STYLES)))
    W, D, H = (round(float(rng.uniform(4.0, 7.5)), 1), round(float(rng.uniform(3.5, 6.0)), 1), round(float(rng.uniform(2.6, 3.4)), 1))
    if room == "corridor":
        W, D = round(float(rng.uniform(6.0, 9.0)), 1), round(float(rng.uniform(2.0, 2.8)), 1)
    lay = Layout(W, D, H, name=f"{style}_{room}", room_type=room, style=style,
                 wall_material=str(rng.choice(WALLS_M)), floor_material=str(rng.choice(FLOORS_M)))
    walls = ["south", "north", "east", "west"]
    dw = str(rng.choice(walls))
    L = lay.wall_length(dw)
    lay.openings.append(Opening("door", dw, round(float(rng.uniform(0.4, max(0.5, L - 1.6))), 1), 0.9, 2.1))
    ww = str(rng.choice([w for w in walls if w != dw]))
    L = lay.wall_length(ww)
    if L > 3.2:
        lay.openings.append(Opening("window", ww, round(float(rng.uniform(0.4, L - 1.8)), 1), 1.4, 1.2, 0.9))
    for p in CORE[room] + COMMON:  # the essentials, then style-matched extras that are not already there
        obj = auto_place(lay, p)
        if obj:
            lay.objects.append(obj)
    for sug in suggest(lay, style, room, n=int(rng.integers(2, 5)), seed=int(rng.integers(0, 10_000))):
        obj = auto_place(lay, sug.prop)
        if obj:
            lay.objects.append(obj)
    return lay


def random_camera(lay: Layout, rng: np.random.Generator) -> Camera:
    shots = standard_shots(lay)
    cam = shots[int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))]  # mostly wide shots: they show the whole room
    j = rng.uniform(-0.2, 0.2, 3) * np.array([1, 1, 0.2])
    pos = (min(max(cam.pos[0] + j[0], 0.3), lay.width - 0.3), min(max(cam.pos[1] + j[1], 0.3), lay.depth - 0.3), cam.pos[2] + j[2])
    return Camera(cam.name, pos, cam.target, cam.lens_mm)


def sketch_from_layout(lay: Layout, cam: Camera, size=(512, 384), rng: np.random.Generator | None = None, messy: bool = False):
    """-> (sketch PIL white-on-black, shaded PIL, View). Clear pen lines by default; messy=True adds rough
    wobble, gaps and specks (useful for training a model to cope with real, sloppy drawings)."""
    rng = rng or np.random.default_rng(0)
    view = rasterize(build_meshes(lay, ceiling=not cam.no_ceiling), cam, size)
    lines = view.lines(3)[:, :, 0]
    lines = augment_sketch(lines, rng) if messy else clean_hand_style(lines, rng)
    return Image.fromarray(np.repeat(lines[:, :, None], 3, axis=2)), Image.fromarray(view.shaded()), view


def caption_for(lay: Layout, time: str) -> str:
    return f"{STYLES[lay.style].split(',')[0]}, {lay.room_type.replace('_', ' ')}, {TIMES[time]}"
