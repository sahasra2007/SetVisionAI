"""Convert the SketchyCOCO *scene-level* data into this project's pair format.

Download "Scene-level data" from https://github.com/sysu-imsl/SketchyCOCO (Google Drive / Baidu),
unzip, and point --root at the folder that contains GT/ and Sketch/ :

  python scripts/prepare_sketchycoco.py --root SketchyCOCO/data/Scene --out data/sketchycoco \
      --split val --limit 500 --captions annotations/captions_val2017.json annotations/captions_train2017.json

Expected layout (from the dataset README):
  Scene/GT/{trainInTrain,valInTrain,val}/<name>.jpg   scene photos
  Scene/Sketch/.../<name>.png                         scene sketches (same name as the photo)
SketchyCOCO ships no text captions. Pass the official COCO captions JSON(s) to get real captions
(photo names are COCO image ids); otherwise --default_caption is used.

Output: <out>/images/*.png, <out>/sketches/*.png (WHITE lines on BLACK), <out>/metadata.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.sketch import prepare_conditioning  # noqa: E402

SPLITS = {"train": ["trainInTrain"], "val": ["valInTrain", "val"], "all": ["trainInTrain", "valInTrain", "val"]}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def load_captions(paths):
    caps = {}
    for p in paths or []:
        for a in json.loads(Path(p).read_text())["annotations"]:
            caps.setdefault(int(a["image_id"]), a["caption"].strip())
    return caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="SketchyCOCO scene folder containing GT/ and Sketch/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=list(SPLITS), default="val")
    ap.add_argument("--limit", type=int, default=0, help="0 = everything")
    ap.add_argument("--size", type=int, default=512, help="output side; originals are small, SD1.5 likes 512")
    ap.add_argument("--captions", nargs="*", help="COCO captions_*.json file(s)")
    ap.add_argument("--default_caption", default="a photo of an outdoor scene")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    sketches = {p.stem: p for p in (root / "Sketch").rglob("*") if p.suffix.lower() in IMG_EXT}
    if not sketches:
        sys.exit(f"No sketches found under {root/'Sketch'} - check --root.")
    caps = load_captions(a.captions)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "sketches").mkdir(parents=True, exist_ok=True)

    rows, missing = [], 0
    for sub in SPLITS[a.split]:
        for gt in sorted(p for p in (root / "GT" / sub).glob("*") if p.suffix.lower() in IMG_EXT):
            sk = sketches.get(gt.stem)
            if sk is None:
                missing += 1
                continue
            m = re.search(r"\d+", gt.stem)
            caption = caps.get(int(m.group())) if m else None
            cond = prepare_conditioning(Image.open(sk), max_side=a.size)
            img = Image.open(gt).convert("RGB").resize(cond.size, Image.LANCZOS)
            img.save(out / "images" / f"{gt.stem}.png")
            cond.save(out / "sketches" / f"{gt.stem}.png")
            rows.append({"image": f"images/{gt.stem}.png", "conditioning_image": f"sketches/{gt.stem}.png",
                         "text": caption or a.default_caption, "split": sub})
            if a.limit and len(rows) >= a.limit:
                break
        if a.limit and len(rows) >= a.limit:
            break
    (out / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} pairs to {out} ({missing} photos had no matching sketch, "
          f"{sum(1 for r in rows if r['text'] != a.default_caption)} with real captions)")


if __name__ == "__main__":
    main()
