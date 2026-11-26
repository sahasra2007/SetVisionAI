"""Benchmark the pretrained ControlNets on any pair folder made by make_synthetic_rooms.py,
prepare_sketchycoco.py or make_pairs.py (no training involved).

  python scripts/eval_pairs.py --data data/rooms --n 30 --controlnets scribble canny mlsd --no_fid

For each model it renders the sketches with the captions, then reports layout fidelity (recall/precision/F1),
CLIP score vs caption and, optionally, FID vs the reference images. Use it to pick the default model.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.evaluate import clip_score, fid, layout_fidelity  # noqa: E402
from setd.presets import RenderSpec  # noqa: E402
from setd.renderer import Renderer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="output of prepare_sketchycoco.py")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--controlnets", nargs="+", default=["scribble"])
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--no_fid", action="store_true", help="FID is unreliable below ~500 images")
    a = ap.parse_args()

    root = Path(a.data)
    rows = [json.loads(l) for l in (root / "metadata.jsonl").read_text().splitlines()[: a.n]]
    results = {}
    for name in a.controlnets:
        r = Renderer(name)
        d = Path(a.out) / name
        (d / "renders").mkdir(parents=True, exist_ok=True)
        stats, images, prompts = [], [], []
        for i, row in enumerate(rows):
            sketch = Image.open(root / row["conditioning_image"])
            # caption only, no style words, so the score reflects the sketch + caption alone
            imgs, cond = r.render(sketch, RenderSpec(scene=row["text"]), n=1, seed=a.seed + i,
                                  steps=a.steps, control_scale=a.control_scale, max_side=max(sketch.size))
            imgs[0].save(d / "renders" / f"{i:05d}.png")
            stats.append(layout_fidelity(np.array(cond.convert("L")), imgs[0]))
            images.append(imgs[0])
            prompts.append(row["text"])
            print(f"[{name}] {i + 1}/{len(rows)}", end="\r")
        res = {k: float(np.mean([s[k] for s in stats])) for k in ("recall", "precision", "f1")}
        res["clip_score"] = clip_score(images, prompts, r.device)
        if not a.no_fid:
            res["fid"] = fid(str(root / "images"), str(d / "renders"), r.device)
        results[name] = res
        del r
        print()
    Path(a.out, "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
