"""Make a small practice dataset of room sketches with NO downloads (a few minutes on a laptop CPU at most).

  python scripts/make_synthetic_rooms.py --n 120 --out data/rooms

Writes <out>/sketches (white lines on black), <out>/images (flat-shaded blockouts), <out>/layouts/*.json and
metadata.jsonl, the same format the benchmark and training scripts read.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.presets import TIMES  # noqa: E402
from setd.synth import caption_for, random_camera, random_layout, sketch_from_layout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", default="data/rooms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--messy", action="store_true", help="rougher, sloppier sketches (more like quick scribbles)")
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("sketches", "images", "layouts"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    times, rows = list(TIMES), []
    for i in range(a.n):
        lay = random_layout(rng)
        cam = random_camera(lay, rng)
        sk, img, _ = sketch_from_layout(lay, cam, (a.width, a.height), rng, messy=a.messy)
        name = f"room_{i:04d}"
        sk.save(out / "sketches" / f"{name}.png")
        img.save(out / "images" / f"{name}.png")
        lay.save(out / "layouts" / f"{name}.json")
        rows.append({"image": f"images/{name}.png", "conditioning_image": f"sketches/{name}.png",
                     "text": caption_for(lay, str(rng.choice(times))), "split": "synthetic"})
        print(f"\r{i + 1}/{a.n}", end="")
    (out / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"\nwrote {len(rows)} pairs to {out}")


if __name__ == "__main__":
    main()
