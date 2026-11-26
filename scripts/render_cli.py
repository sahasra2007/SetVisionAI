"""Command-line rendering:
  python scripts/render_cli.py --sketch room.png --scene "detective office" --style noir_1940s \
      --time night --weather rain --mood tense --n 4 --out out/
  python scripts/render_cli.py --sketch room.png --script scene12.txt --variants day_night
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.history import VersionStore  # noqa: E402
from setd.presets import RenderSpec, day_night_variants, mood_variants, script_to_spec  # noqa: E402
from setd.renderer import DEFAULT_CONTROLNET, Renderer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch", required=True)
    ap.add_argument("--scene", default="interior film set")
    ap.add_argument("--script", help="text file with a scene (slug line is parsed into a starting spec)")
    for k in ("style", "mood", "time", "weather"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--lens", type=int)
    ap.add_argument("--variants", choices=["none", "day_night", "mood"], default="none")
    ap.add_argument("--controlnet", default=DEFAULT_CONTROLNET,
                    help="scribble | mlsd | lineart | canny, or a path/HF id of your own")
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out")
    ap.add_argument("--store", default="store")
    a = ap.parse_args()

    spec = script_to_spec(Path(a.script).read_text()) if a.script else RenderSpec(scene=a.scene)
    spec = RenderSpec(**{**spec.__dict__, **{k: v for k, v in dict(style=a.style, mood=a.mood, time=a.time,
                                                                     weather=a.weather, lens_mm=a.lens).items() if v}})
    specs = {"none": [spec], "day_night": day_night_variants(spec), "mood": mood_variants(spec)}[a.variants]

    r, store, out = Renderer(a.controlnet), VersionStore(a.store), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sketch = Image.open(a.sketch)
    for si, sp in enumerate(specs):
        images, cond = r.render(sketch, sp, n=a.n, seed=a.seed, control_scale=a.control_scale)
        for i, im in enumerate(images):
            im.save(out / f"render_{si}_{i}.png")
            store.add(im, cond, {"prompt": sp.prompt(), "spec": sp.__dict__, "seed": a.seed + i})
        print(f"[{si}] {sp.prompt()[:100]}...")


if __name__ == "__main__":
    main()
