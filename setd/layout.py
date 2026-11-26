"""Scene layout: a rectangular room (metres) with objects, doors/windows, people and cameras.

Coordinates: x along room width, y along room depth, z up. The floor spans (0,0)-(W,D).
Walls: south y=0, east x=W, north y=D, west x=0. An opening's `offset` is the distance (m)
from the wall's start (south/north: from x=0; west/east: from y=0) to the opening's near edge.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

WALLS = ("south", "east", "north", "west")


def _pick(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Obj:
    name: str
    kind: str = "generic"
    x: float = 0.0   # centre
    y: float = 0.0
    w: float = 1.0   # size along the object's local x
    d: float = 1.0   # size along local y
    h: float = 1.0
    z: float = 0.0   # bottom height above the floor
    rot: float = 0.0  # degrees, counter-clockwise from +x
    material: str = "wood"
    acquire: str = "build"  # build | buy | rent
    cost: float | None = None  # overrides the price table
    tags: list = field(default_factory=list)

    def corners(self) -> list[tuple[float, float]]:
        c, s = math.cos(math.radians(self.rot)), math.sin(math.radians(self.rot))
        return [(self.x + lx * c - ly * s, self.y + lx * s + ly * c)
                for lx, ly in ((-self.w / 2, -self.d / 2), (self.w / 2, -self.d / 2),
                               (self.w / 2, self.d / 2), (-self.w / 2, self.d / 2))]

    def aabb(self) -> tuple[float, float, float, float, float, float]:
        pts = self.corners()
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return (min(xs), min(ys), self.z, max(xs), max(ys), self.z + self.h)


@dataclass
class Opening:
    kind: str = "door"  # door | window
    wall: str = "south"
    offset: float = 1.0
    width: float = 0.9
    height: float = 2.1
    sill: float = 0.0


@dataclass
class Person:
    name: str = "actor"
    x: float = 0.0
    y: float = 0.0
    height: float = 1.75
    facing: float = 0.0  # degrees


@dataclass
class Layout:
    width: float
    depth: float
    height: float = 3.0
    name: str = "set"
    room_type: str = "room"
    style: str | None = None
    wall_material: str = "plaster_paint"
    floor_material: str = "hardwood"
    wall_thickness: float = 0.12
    details: bool = True  # baseboards, window/door frames, furniture parts (more lines in sketches)
    objects: list = field(default_factory=list)
    openings: list = field(default_factory=list)
    people: list = field(default_factory=list)
    cameras: list = field(default_factory=list)      # raw dicts, see camera.Camera.from_dict
    walkthrough: list = field(default_factory=list)  # raw camera dicts used as waypoints

    def wall_length(self, wall: str) -> float:
        return self.width if wall in ("south", "north") else self.depth

    def opening_zone(self, op: Opening, depth: float) -> tuple[float, float, float, float]:
        """Floor rectangle (x0,y0,x1,y1) just inside an opening, `depth` metres deep."""
        a, b = op.offset, op.offset + op.width
        W, D = self.width, self.depth
        return {"south": (a, 0, b, depth), "north": (a, D - depth, b, D),
                "west": (0, a, depth, b), "east": (W - depth, a, W, b)}[op.wall]

    def opening_inside_point(self, op: Opening, inset: float = 0.2) -> tuple[float, float]:
        m = op.offset + op.width / 2
        return {"south": (m, inset), "north": (m, self.depth - inset),
                "west": (inset, m), "east": (self.width - inset, m)}[op.wall]

    def validate(self) -> None:
        if self.width <= 0 or self.depth <= 0 or self.height <= 0:
            raise ValueError("room dimensions must be positive")
        for o in self.openings:
            if o.wall not in WALLS:
                raise ValueError(f"opening wall must be one of {WALLS}, got {o.wall!r}")
        for o in self.objects:
            if min(o.w, o.d, o.h) <= 0:
                raise ValueError(f"object {o.name!r} has a non-positive size")

    @classmethod
    def from_dict(cls, d: dict) -> "Layout":
        d = dict(d)
        objs = [_pick(Obj, o) for o in d.pop("objects", [])]
        ops = [_pick(Opening, o) for o in d.pop("openings", [])]
        ppl = [_pick(Person, o) for o in d.pop("people", [])]
        names = {f.name for f in fields(cls)} - {"objects", "openings", "people"}
        lay = cls(**{k: v for k, v in d.items() if k in names})
        lay.objects, lay.openings, lay.people = objs, ops, ppl
        lay.validate()
        return lay

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path) -> "Layout":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))
