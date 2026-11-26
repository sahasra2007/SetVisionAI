"""Build (image, sketch, caption) training pairs from a folder of set photos / renders.

  python scripts/make_pairs.py --images photos/ --out data/pairs --captions captions.json

captions.json (optional): {"file.jpg": "1940s noir office, night, rain"}. Missing captions
fall back to --default_caption. Output matches the ControlNet training format:
data/pairs/metadata.jsonl with fields image, conditioning_image, text.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.sketch import augment_sketch, photo_to_lines  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--captions")
    ap.add_argument("--default_caption", default="photorealistic film set interior")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--method", default="mixed", choices=["canny", "xdog", "mixed"])
    ap.add_argument("--copies", type=int, default=2, help="different synthetic sketches per image")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "sketches").mkdir(parents=True, exist_ok=True)
    caps = json.loads(Path(a.captions).read_text()) if a.captions else {}
    rng = np.random.default_rng(a.seed)

    rows = []
    paths = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    for p in paths:
        img = Image.open(p).convert("RGB")
        s = a.size / min(img.size)  # resize short side, center crop to square
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
        l, t = (img.width - a.size) // 2, (img.height - a.size) // 2
        img = img.crop((l, t, l + a.size, t + a.size))
        base = photo_to_lines(img, a.method)
        img.save(out / "images" / f"{p.stem}.png")
        for c in range(a.copies):
            sk = augment_sketch(base, rng)
            name = f"{p.stem}_{c}.png"
            Image.fromarray(sk).convert("RGB").save(out / "sketches" / name)
            rows.append({"image": f"images/{p.stem}.png", "conditioning_image": f"sketches/{name}",
                         "text": caps.get(p.name, a.default_caption)})
    (out / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(paths)} images -> {len(rows)} pairs in {out}")


if __name__ == "__main__":
    main()
