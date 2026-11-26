"""Set-dressing suggestions: style/room-aware props from a catalogue, with collision-aware auto placement.

The catalogue is a starting point you should extend with your art department's props.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

from .layout import Layout, Obj
from .safety import check


@dataclass(frozen=True)
class Prop:
    name: str
    kind: str
    size: tuple      # w, d, h in metres
    place: str       # wall | corner | center | on:<kind>
    styles: tuple
    rooms: tuple
    material: str = "wood"
    z: float = 0.0   # for wall-mounted items
    phrase: str = ""  # added to the image prompt


def _p(name, kind, size, place, styles, rooms=("any",), material="wood", z=0.0, phrase=""):
    return Prop(name, kind, size, place, tuple(styles), tuple(rooms), material, z, phrase or name)


CATALOG = [
    # noir
    _p("banker's desk lamp", "lamp", (0.2, 0.2, 0.45), "on:desk", ["noir_1940s", "victorian"], ["office"], "metal", phrase="green banker's lamp on the desk"),
    _p("rotary telephone", "phone", (0.2, 0.2, 0.15), "on:desk", ["noir_1940s"], ["office"], "metal", phrase="rotary telephone"),
    _p("hat and coat rack", "coat_rack", (0.4, 0.4, 1.8), "corner", ["noir_1940s", "victorian"], ["office", "corridor", "living_room"], phrase="hat and coat rack"),
    _p("steel filing cabinet", "cabinet", (0.5, 0.6, 1.3), "wall", ["noir_1940s", "brutalist"], ["office"], "metal", phrase="steel filing cabinet"),
    _p("leather armchair", "armchair", (0.8, 0.8, 0.9), "wall", ["noir_1940s", "victorian"], ["office", "living_room"], "leather", phrase="worn leather armchair"),
    _p("wall clock", "clock", (0.4, 0.05, 0.4), "wall", ["noir_1940s", "victorian", "rustic"], z=2.0, phrase="round wall clock"),
    # art deco
    _p("sunburst mirror", "mirror", (1.0, 0.05, 1.0), "wall", ["art_deco"], z=1.2, material="metal", phrase="gilded sunburst mirror"),
    _p("curved velvet sofa", "sofa", (2.0, 0.9, 0.8), "wall", ["art_deco"], ["living_room"], "fabric", phrase="curved velvet sofa"),
    _p("brass floor lamp", "lamp", (0.35, 0.35, 1.7), "corner", ["art_deco", "modern_minimal"], material="metal", phrase="brass floor lamp"),
    _p("lacquer side table", "table", (0.5, 0.5, 0.55), "wall", ["art_deco"], phrase="black lacquer side table"),
    # brutalist
    _p("concrete bench", "bench", (1.8, 0.5, 0.45), "wall", ["brutalist"], material="concrete", phrase="cast concrete bench"),
    _p("steel shelving", "shelf", (1.2, 0.4, 2.0), "wall", ["brutalist", "scifi_corridor"], material="metal", phrase="industrial steel shelving"),
    # sci-fi
    _p("wall console", "console", (1.2, 0.3, 1.1), "wall", ["scifi_corridor"], ["corridor", "any"], "metal", phrase="glowing wall console"),
    _p("cargo crate", "crate", (0.8, 0.6, 0.6), "corner", ["scifi_corridor"], material="metal", phrase="stacked cargo crate"),
    _p("holo table", "table", (1.2, 1.2, 0.9), "center", ["scifi_corridor"], ["any"], "metal", phrase="holographic projection table"),
    # victorian
    _p("grandfather clock", "clock", (0.5, 0.35, 2.0), "corner", ["victorian"], phrase="tall grandfather clock"),
    _p("ornate bookcase", "shelf", (1.4, 0.4, 2.2), "wall", ["victorian", "noir_1940s"], ["office", "living_room"], phrase="ornate carved bookcase"),
    _p("persian rug", "rug", (3.0, 2.0, 0.02), "center", ["victorian", "art_deco", "rustic"], ["living_room", "office", "bedroom"], "fabric", phrase="persian rug"),
    _p("wingback chair", "armchair", (0.8, 0.8, 1.0), "wall", ["victorian"], ["living_room", "bedroom"], "fabric", phrase="wingback chair"),
    # modern
    _p("low sofa", "sofa", (2.1, 0.9, 0.7), "wall", ["modern_minimal"], ["living_room"], "fabric", phrase="low linen sofa"),
    _p("round coffee table", "table", (0.9, 0.9, 0.4), "center", ["modern_minimal"], ["living_room"], phrase="round oak coffee table"),
    _p("floor plant", "plant", (0.5, 0.5, 1.2), "corner", ["modern_minimal", "any"], material="plant", phrase="large potted plant"),
    # rustic
    _p("farmhouse table", "table", (1.8, 0.9, 0.76), "center", ["rustic"], ["kitchen", "living_room"], phrase="long farmhouse table"),
    _p("wood stove", "stove", (0.6, 0.5, 0.9), "corner", ["rustic"], material="metal", phrase="cast-iron wood stove"),
    _p("wicker basket", "basket", (0.4, 0.4, 0.3), "wall", ["rustic"], phrase="wicker basket"),
    # generic
    _p("bookshelf", "shelf", (1.2, 0.35, 1.9), "wall", ["any"], ["office", "living_room", "bedroom"], phrase="loaded bookshelf"),
    _p("potted plant", "plant", (0.4, 0.4, 0.9), "corner", ["any"], material="plant", phrase="potted plant"),
    _p("area rug", "rug", (2.5, 1.8, 0.02), "center", ["any"], ["living_room", "bedroom", "office"], "fabric", phrase="area rug"),
    _p("floor lamp", "lamp", (0.3, 0.3, 1.6), "corner", ["any"], material="metal", phrase="floor lamp"),
    _p("framed picture", "picture", (0.9, 0.04, 0.65), "wall", ["any"], z=1.4, material="wood", phrase="framed picture on the wall"),
    _p("second picture", "picture2", (0.6, 0.04, 0.8), "wall", ["any"], z=1.3, material="wood", phrase="small framed painting"),
    _p("pendant lamp", "pendant", (0.5, 0.5, 0.7), "center", ["any"], z=2.0, material="fabric", phrase="pendant lamp hanging from the ceiling"),
    _p("side table", "sidetable", (0.5, 0.5, 0.55), "wall", ["any"], ["living_room", "bedroom", "office"], phrase="small side table"),
    _p("stack of books", "books", (0.3, 0.22, 0.14), "on:desk", ["any"], ["office"], "fabric", phrase="stack of books"),
    _p("table vase", "vase", (0.14, 0.14, 0.32), "on:table", ["any"], ["living_room", "kitchen"], "glass", phrase="vase of flowers"),
    _p("waste bin", "bin", (0.3, 0.3, 0.35), "corner", ["any"], ["office", "bedroom"], "metal", phrase="waste bin"),
]


@dataclass
class Suggestion:
    prop: Prop
    score: float
    reason: str


def suggest(layout: Layout, style: str | None = None, room_type: str | None = None, n: int = 6,
            rejected=(), seed: int = 0) -> list[Suggestion]:
    style, room = style or layout.style, room_type or layout.room_type
    have = {o.kind for o in layout.objects}
    rng = random.Random(seed)
    scored = []
    for p in CATALOG:
        if p.name in rejected or p.kind in have:
            continue
        s_match = 2.0 if style in p.styles else (0.4 if "any" in p.styles else 0.0)
        r_match = 1.0 if room in p.rooms else (0.3 if "any" in p.rooms else 0.0)
        if s_match == 0 or (r_match == 0 and "any" not in p.rooms):
            continue
        if p.place.startswith("on:") and not any(o.kind == p.place[3:] for o in layout.objects):
            continue  # nothing to put it on
        why = f"fits {style or 'any'} style" + (f" and a {room}" if r_match >= 1.0 else "")
        scored.append(Suggestion(p, s_match + r_match + rng.random() * 0.1, why))
    return sorted(scored, key=lambda s: -s.score)[:n]


def _candidates(layout: Layout, prop: Prop):
    w, d, h = prop.size
    W, D = layout.width, layout.depth
    gap = 0.03
    if prop.place == "center":
        for dx, dy in ((0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6)):
            yield W / 2 + dx, D / 2 + dy, 0.0, prop.z
    elif prop.place == "corner":
        m = max(w, d) / 2 + gap
        for x, y, r in ((m, m, 315), (W - m, m, 45), (W - m, D - m, 135), (m, D - m, 225)):  # back toward the corner
            yield x, y, r, prop.z
    elif prop.place.startswith("on:"):
        for o in layout.objects:
            if o.kind == prop.place[3:]:
                for fx, fy in ((-0.3, 0.0), (0.3, 0.0), (0.0, 0.25), (0.0, -0.25), (-0.3, 0.25), (0.3, -0.25)):
                    yield o.x + fx * o.w, o.y + fy * o.d, o.rot, o.z + o.h
    else:  # wall: slide along each wall
        step = 0.25
        for wall, rot in (("south", 0), ("north", 180), ("west", 270), ("east", 90)):  # local -y (the back) faces the wall
            length = W if wall in ("south", "north") else D
            t = w / 2 + gap
            while t <= length - w / 2 - gap:
                x, y = {"south": (t, d / 2 + gap), "north": (t, D - d / 2 - gap),
                        "west": (d / 2 + gap, t), "east": (W - d / 2 - gap, t)}[wall]
                yield x, y, rot, prop.z
                t += step


def _issues(layout: Layout) -> set:
    return {(f.code, f.message) for f in check(layout) if f.level == "error" or f.code == "overlap"}


def _stacked_clash(layout: Layout, obj: Obj) -> bool:
    """Two dressing items sitting on the same surface must not overlap in plan."""
    a = obj.aabb()
    for o in layout.objects:
        if "stacked" in o.tags and abs(o.z - obj.z) < 0.05:
            b = o.aabb()
            if a[0] < b[3] and b[0] < a[3] and a[1] < b[4] and b[1] < a[4]:
                return True
    return False


def auto_place(layout: Layout, prop: Prop, name: str | None = None) -> Obj | None:
    """First candidate position that adds no new safety errors and no new overlaps, or None."""
    before = _issues(layout)
    w, d, h = prop.size
    stacked = prop.place.startswith("on:")
    for x, y, rot, z in _candidates(layout, prop):
        obj = Obj(name or prop.name, prop.kind, x, y, w, d, h, z, rot, prop.material,
                  tags=["dressing"] + (["stacked"] if stacked else []))
        if stacked and _stacked_clash(layout, obj):
            continue
        trial = copy.deepcopy(layout)
        trial.objects.append(obj)
        if _issues(trial) <= before:
            return obj
    return None


def apply(layout: Layout, suggestion: Suggestion) -> Obj | None:
    obj = auto_place(layout, suggestion.prop)
    if obj:
        layout.objects.append(obj)
    return obj


def prompt_phrases(suggestions) -> str:
    return ", ".join(s.prop.phrase for s in suggestions)
