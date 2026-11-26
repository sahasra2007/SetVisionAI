"""Sketch or render -> walkable 3D (GLB + HTML viewer), without the web app.

  python scripts/walk_cli.py --image parlor_sketch.png --sketch --scene "victorian parlor" --style victorian --out walk_out
  python scripts/walk_cli.py --image my_render.png --out walk_out          # already a render/photo
Open walk_out/walkthrough.html in a browser (needs internet for three.js). The .glb opens in Blender / Unreal.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image  # noqa: E402

from setd import photo_match, walkable  # noqa: E402
from setd.depth3d import estimate_depth  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--sketch", action="store_true", help="force: the image is a sketch, render it with the AI first (default: auto-detect)")
ap.add_argument("--photo", action="store_true", help="force: the image is a photo/render, use it as it is")
ap.add_argument("--scene", default="interior film set")
ap.add_argument("--style", default=None)
ap.add_argument("--controlnet", default="scribble")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--far", type=float, default=10.0, help="metres to the farthest thing")
ap.add_argument("--fov", type=float, default=65.0)
ap.add_argument("--step", type=int, default=4)
ap.add_argument("--solidity", type=float, default=0.6)
ap.add_argument("--max_elems", type=int, default=16)
ap.add_argument("--out", default="walk_out")
a = ap.parse_args()

img = Image.open(a.image).convert("RGB")
is_sketch = a.sketch or (not a.photo and photo_match.looks_like_sketch(img))
if is_sketch:
    from setd.presets import RenderSpec
    from setd.renderer import Renderer
    scene = photo_match.scene_text(a.scene, photo_match.describe(img), default_scene="interior film set")
    print("rendering sketch as:", scene)
    spec = RenderSpec(scene=scene, **({"style": a.style} if a.style else {}))
    img = Renderer(a.controlnet).render(img, spec, n=1, seed=a.seed, steps=25, max_side=768)[0][0]
elif max(img.size) > 1024:
    img.thumbnail((1024, 1024))
os.makedirs(a.out, exist_ok=True)
img.save(os.path.join(a.out, "picture.png"))
res = walkable.make_walkable(img, photo_match.refine_depth(img, estimate_depth(img)), a.out, texture=photo_match.sharpen_texture(img), max_elems=a.max_elems, fov=a.fov, far=a.far, step=a.step, solidity=a.solidity)
print(f"{len(res['elements']) - 1} elements ({res['method']}):", ", ".join(k for k in res["elements"] if k != "background"))
print("open", res["html"])
