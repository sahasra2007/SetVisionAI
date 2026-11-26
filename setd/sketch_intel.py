"""Sketch intelligence: what objects are in the picture and WHERE (left / centre / right, foreground / background, size).

Uses the same pieces as the walk-through (depth, SAM masks, CLIP names). The pure functions below only need numpy,
so they are tested without models. Results feed the render prompt, so the AI is told what the sketch contains."""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

_WORDS = {"left": "on the left", "centre": "in the centre", "right": "on the right"}


def describe_elements(masks: list[np.ndarray], names: list[str], depth: np.ndarray) -> list[dict]:
    """-> one dict per element: label, side, zone (foreground/midground/background), size, bbox, area_pct.
    depth: 1 = near, 0 = far (any size; resized to the masks)."""
    if not masks:
        return []
    h, w = masks[0].shape
    if depth.shape != (h, w):
        import cv2
        depth = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)
    out = []
    for m, name in zip(masks, names):
        ys, xs = np.where(m)
        cx = xs.mean() / w
        side = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "centre")
        z = float(np.median(d[m]))
        zone = "foreground" if z > 0.62 else ("midground" if z > 0.35 else "background")
        frac = m.sum() / float(h * w)
        size = "large" if frac > 0.12 else ("medium" if frac > 0.04 else "small")
        out.append({"label": name, "side": side, "zone": zone, "size": size, "area_pct": round(100 * frac, 1),
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "depth": round(z, 2)})
    return out


def _named(items):
    return [i for i in items if not i["label"].startswith("element ")]


def prompt_phrase(items: list[dict], max_items: int = 8) -> str:
    """Short composition phrase for the image prompt, e.g. 'two armchair on the left foreground, sofa in the centre midground'.
    Only named elements are used (unnamed ones would only add noise)."""
    groups: "OrderedDict[tuple, int]" = OrderedDict()
    for i in sorted(_named(items), key=lambda i: -i["area_pct"])[:max_items]:
        groups[(i["label"], i["side"], i["zone"])] = groups.get((i["label"], i["side"], i["zone"]), 0) + 1
    parts = [(f"{n} " if n > 1 else "") + f"{lab} {_WORDS[side]} {zone}" for (lab, side, zone), n in groups.items()]
    return ("composition: " + ", ".join(parts)) if parts else ""


def report_md(items: list[dict]) -> str:
    if not items:
        return "No separate objects were found. Try a cleaner or larger sketch, or analyse a render instead."
    rows = ["| # | object | where | depth | size |", "|---|---|---|---|---|"]
    for k, i in enumerate(sorted(items, key=lambda i: (-i["depth"], i["side"])), 1):
        rows.append(f"| {k} | {i['label']} | {i['side']} | {i['zone']} | {i['size']} ({i['area_pct']}% of picture) |")
    named = len(_named(items))
    note = "" if named == len(items) else f"\n\n{len(items) - named} object(s) could not be named confidently and are listed as “element N”."
    return "\n".join(rows) + note


def analyse(image, depth, max_elems: int = 14) -> list[dict]:
    """Full analysis of a picture (loads SAM + CLIP on first use; falls back gracefully)."""
    from .walkable import label_elements, segment_elements

    masks, _ = segment_elements(image, depth, max_elems=max_elems)
    names = label_elements(image, masks) if masks else []
    return describe_elements(masks, names, depth)
