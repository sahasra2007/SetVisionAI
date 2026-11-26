"""Render several camera views of one Layout with a shared prompt and seed, using the layout's own
depth / line drawings as ControlNet input. This makes the views geometrically consistent (they come from
the same 3D scene). Appearance consistency (same wallpaper, same wood) is only approximate; an optional
IP-Adapter reference image from the first view nudges later views to match it.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from .camera import Camera, rasterize
from .geometry3d import build_meshes
from .layout import Layout
from .presets import RenderSpec


def guide_images(layout: Layout, cameras: list[Camera], size=(768, 512), kind: str = "depth") -> list[Image.Image]:
    out = []
    for cam in cameras:
        view = rasterize(build_meshes(layout, ceiling=not cam.no_ceiling), cam, size)
        arr = view.depth_image() if kind == "depth" else view.lines()
        out.append(Image.fromarray(arr))
    return out


def render_views(renderer, layout: Layout, cameras: list[Camera], spec: RenderSpec, size=(768, 512),
                 seed: int = 0, kind: str = "depth", reference: bool = True, out_dir=None, **kw) -> list[Image.Image]:
    """`renderer` must be a setd.renderer.Renderer built with a ControlNet that matches `kind`
    ("depth" -> Renderer("depth"), "lines" -> Renderer("mlsd") or "scribble")."""
    guides = guide_images(layout, cameras, size, kind)
    if reference:
        renderer.enable_reference()
    results, ref = [], None
    for cam, g in zip(cameras, guides):
        imgs = renderer.render_cond(g, spec, n=1, seed=seed, reference=ref, **kw)
        results.append(imgs[0])
        if reference and ref is None:
            ref = imgs[0]  # first view becomes the style reference for the rest
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            imgs[0].save(Path(out_dir) / f"{cam.name}.png")
    return results
