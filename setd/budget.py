"""Rough build/buy/rent cost estimate for a layout.

PRICES BELOW ARE ILLUSTRATIVE PLACEHOLDERS, not market data. Pass your own price file
(same structure, JSON) for real numbers; set `Obj.cost` to override any single item.
"""
from __future__ import annotations

import json
from pathlib import Path

from .layout import Layout

DEFAULT_PRICES = {
    "currency": "USD",
    "wall_per_m2": {"plaster_paint": 12, "wallpaper": 18, "wood_paneling": 55, "brick_veneer": 40,
                    "concrete": 30, "metal_panel": 90, "default": 20},
    "floor_per_m2": {"hardwood": 70, "carpet": 25, "tile": 45, "concrete_floor": 30, "marble": 150, "default": 40},
    "ceiling_per_m2": 15,
    "object": {  # per item: cost if built / bought / rented for the shoot
        "sofa": {"build": 600, "buy": 450, "rent": 90}, "armchair": {"build": 350, "buy": 250, "rent": 50},
        "chair": {"build": 120, "buy": 80, "rent": 15}, "desk": {"build": 450, "buy": 300, "rent": 60},
        "table": {"build": 300, "buy": 200, "rent": 45}, "bed": {"build": 700, "buy": 500, "rent": 100},
        "shelf": {"build": 400, "buy": 250, "rent": 50}, "cabinet": {"build": 350, "buy": 220, "rent": 40},
        "lamp": {"build": 60, "buy": 45, "rent": 10}, "plant": {"build": 40, "buy": 30, "rent": 12},
        "rug": {"build": 150, "buy": 120, "rent": 25}, "mirror": {"build": 140, "buy": 100, "rent": 20},
        "coat_rack": {"build": 70, "buy": 50, "rent": 10}, "bench": {"build": 180, "buy": 120, "rent": 25},
        "clock": {"build": 250, "buy": 180, "rent": 35}, "phone": {"build": 40, "buy": 30, "rent": 8},
        "console": {"build": 500, "buy": 400, "rent": 80}, "crate": {"build": 60, "buy": 45, "rent": 10},
        "stove": {"build": 500, "buy": 350, "rent": 60}, "basket": {"build": 25, "buy": 18, "rent": 5},
        "generic": {"build": 150, "buy": 100, "rent": 20},
    },
    "opening": {"door": 350, "window": 300},
    "material_factor": {"marble": 1.8, "metal": 1.3, "leather": 1.4, "glass": 1.5},  # applied to props
    "labor_pct": 0.35,
    "contingency_pct": 0.15,
}


def load_prices(path=None) -> dict:
    if not path:
        return DEFAULT_PRICES
    return {**DEFAULT_PRICES, **json.loads(Path(path).read_text())}


def estimate(layout: Layout, prices: dict | None = None) -> dict:
    P = prices or DEFAULT_PRICES
    lines = []

    def add(category, item, qty, unit, unit_cost, basis=""):
        lines.append({"category": category, "item": item, "qty": round(qty, 2), "unit": unit,
                      "unit_cost": round(unit_cost, 2), "total": round(qty * unit_cost, 2), "basis": basis})

    W, D, H = layout.width, layout.depth, layout.height
    wall_area = 2 * (W + D) * H - sum(o.width * o.height for o in layout.openings)
    add("surfaces", f"walls ({layout.wall_material})", wall_area, "m2",
        P["wall_per_m2"].get(layout.wall_material, P["wall_per_m2"]["default"]), "net of openings")
    add("surfaces", f"floor ({layout.floor_material})", W * D, "m2",
        P["floor_per_m2"].get(layout.floor_material, P["floor_per_m2"]["default"]))
    add("surfaces", "ceiling", W * D, "m2", P["ceiling_per_m2"])
    for o in layout.openings:
        add("openings", o.kind, 1, "each", P["opening"].get(o.kind, 300))
    for o in layout.objects:
        table = P["object"].get(o.kind, P["object"]["generic"])
        base = o.cost if o.cost is not None else table.get(o.acquire, table["build"])
        factor = 1.0 if o.cost is not None else P["material_factor"].get(o.material, 1.0)
        add("props", f"{o.name} ({o.kind})", 1, o.acquire, base * factor,
            "manual cost" if o.cost is not None else f"table price x{factor}")

    subtotal = sum(l["total"] for l in lines)
    labor = subtotal * P["labor_pct"]
    cont = (subtotal + labor) * P["contingency_pct"]
    by_cat: dict[str, float] = {}
    for l in lines:
        by_cat[l["category"]] = round(by_cat.get(l["category"], 0) + l["total"], 2)
    drivers = sorted(lines, key=lambda l: -l["total"])[:3]
    flags = [f"{l['item']} is {l['total'] / subtotal:.0%} of the subtotal" for l in drivers if l["total"] / subtotal > 0.25]
    return {"currency": P["currency"], "lines": lines, "subtotal": round(subtotal, 2), "labor": round(labor, 2),
            "contingency": round(cont, 2), "total": round(subtotal + labor + cont, 2), "by_category": by_cat,
            "top_drivers": [d["item"] for d in drivers], "flags": flags,
            "note": "Illustrative placeholder prices; replace with local quotes before relying on this."}


def to_markdown(est: dict) -> str:
    cur = est["currency"]
    rows = ["# Budget estimate", "", f"_{est['note']}_", "", f"| Category | Item | Qty | Unit cost ({cur}) | Total ({cur}) |", "|---|---|---|---|---|"]
    rows += [f"| {l['category']} | {l['item']} | {l['qty']} {l['unit']} | {l['unit_cost']} | {l['total']} |" for l in est["lines"]]
    rows += ["", f"- Subtotal: **{est['subtotal']} {cur}**", f"- Labour: {est['labor']} {cur}",
             f"- Contingency: {est['contingency']} {cur}", f"- **Total: {est['total']} {cur}**", ""]
    rows += [f"- Note: {f}" for f in est["flags"]]
    return "\n".join(rows) + "\n"
