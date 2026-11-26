"""Plan a scene from a layout file: safety, budget, dressing, 3D export, shot previews, walkthrough.

  python scripts/plan_scene.py --layout examples/detective_office.json --out plan_out
  python scripts/plan_scene.py --layout examples/detective_office.json --suggest 4 --walkthrough
  python scripts/plan_scene.py --layout my_set.json --render          # photoreal views (GPU, depth ControlNet)

Everything except --render and --stylize runs on CPU with no model downloads.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd import budget, dressing, export, safety  # noqa: E402
from setd.camera import Camera, camera_path, rasterize, standard_shots, visibility, walkthrough_cameras  # noqa: E402
from setd.geometry3d import build_meshes  # noqa: E402
from setd.layout import Layout  # noqa: E402
from setd.multiview import render_views  # noqa: E402
from setd.presets import RenderSpec  # noqa: E402
from setd.report import counts, to_markdown  # noqa: E402
from setd.video import write_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", default="plan_out")
    ap.add_argument("--subject", help="object name the medium/close shots frame")
    ap.add_argument("--style")
    ap.add_argument("--prices", help="JSON price file overriding the placeholder prices")
    ap.add_argument("--suggest", type=int, default=0, help="add N set-dressing props (auto-placed)")
    ap.add_argument("--size", default="768x512")
    ap.add_argument("--render", action="store_true", help="photoreal views through the depth ControlNet (GPU)")
    ap.add_argument("--walkthrough", action="store_true")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--stylize", action="store_true", help="also run every walkthrough frame through the model (slow, may flicker)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "shots").mkdir(parents=True, exist_ok=True)
    size = tuple(int(v) for v in a.size.split("x"))
    layout = Layout.load(a.layout)
    if a.style:
        layout.style = a.style
    summary = [f"# Plan for {layout.name}", ""]

    if a.suggest:
        sug = dressing.suggest(layout, n=a.suggest)
        lines = ["# Set dressing", ""]
        for s in sug:
            obj = dressing.apply(layout, s)
            lines.append(f"- **{s.prop.name}** ({s.reason}): " + (f"placed at ({obj.x:.2f}, {obj.y:.2f})" if obj else "no free spot"))
        (out / "dressing.md").write_text("\n".join(lines) + "\n")
        layout.save(out / "layout_dressed.json")
        summary.append(f"- Dressing: {len(sug)} suggestions (see dressing.md, layout_dressed.json)")

    cams = [Camera.from_dict(c) for c in layout.cameras] or standard_shots(layout, a.subject)
    findings = safety.check(layout, cams)
    (out / "safety.md").write_text(to_markdown(findings, "Safety check", safety.rule_note()))
    c = counts(findings)
    summary.append(f"- Safety: {c['error']} errors, {c['warning']} warnings (safety.md)")

    est = budget.estimate(layout, budget.load_prices(a.prices))
    (out / "budget.md").write_text(budget.to_markdown(est))
    (out / "budget.json").write_text(json.dumps(est, indent=2))
    summary.append(f"- Budget: {est['total']} {est['currency']} (placeholder prices unless you pass --prices)")

    meshes = build_meshes(layout)
    export.to_obj(meshes, out / "scene.obj")
    export.to_glb(meshes, out / "scene.glb")
    export.blender_script(meshes, cams, out / "scene_blender.py")
    summary.append("- Export: scene.obj, scene.glb, scene_blender.py (run inside Blender)")

    for cam in cams:
        v = rasterize(build_meshes(layout, ceiling=not cam.no_ceiling), cam, size)
        for kind, arr in (("shaded", v.shaded()), ("lines", v.lines()), ("depth", v.depth_image())):
            Image.fromarray(arr).save(out / "shots" / f"{cam.name}_{kind}.png")
        vis = ", ".join(f"{p.name} {visibility(cam, layout, p):.0%}" for p in layout.people)
        summary.append(f"- Shot `{cam.name}`: {cam.lens_mm:.0f} mm, {cam.hfov_deg():.0f} deg" + (f"; actor visibility: {vis}" if vis else ""))

    spec = RenderSpec(scene=f"interior {layout.room_type}", style=layout.style)
    if a.render:
        from setd.renderer import Renderer

        r = Renderer("depth")
        render_views(r, layout, cams, spec, size, a.seed, "depth", True, out / "renders")
        summary.append("- Photoreal renders: renders/ (geometry from the layout; appearance is approximately consistent)")

    if a.walkthrough:
        wps = walkthrough_cameras(layout)
        path = camera_path(wps, a.frames)
        frames = [rasterize(build_meshes(layout), c, size).shaded() for c in path]
        write_video(frames, out / "walkthrough_preview.mp4")
        summary.append(f"- Walkthrough preview: walkthrough_preview.mp4 ({a.frames} frames)")
        if a.stylize:
            from setd.multiview import guide_images
            from setd.renderer import Renderer

            r = Renderer("depth")
            guides = guide_images(layout, path, size, "depth")
            real = [np.array(r.render_cond(g, spec, n=1, seed=a.seed)[0]) for g in guides]
            write_video(real, out / "walkthrough_photoreal.mp4")
            summary.append("- Walkthrough photoreal: walkthrough_photoreal.mp4 (per-frame generation; expect some flicker)")

    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
