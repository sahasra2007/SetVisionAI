"""Download some photos (and captions, if the dataset has them) from a PUBLIC Hugging Face dataset, so you can train
without uploading anything. Streams, so only the images you ask for are downloaded (not the whole dataset).

  pip install datasets
  python scripts/get_hf_images.py --dataset <owner/name> --n 300 --out /content/mine/photos [--keyword interior]

Find a dataset at https://huggingface.co/datasets (search "interior design" or "room"; check its licence allows your use).
Then:  python scripts/make_pairs.py --images <out> --captions <out>/captions.json --out data/pairs
"""
import argparse
import json
from pathlib import Path

from PIL import Image


def first_image_column(row: dict) -> str | None:
    return next((k for k, v in row.items() if isinstance(v, Image.Image)), None)


def first_text_column(row: dict, prefer=("text", "caption", "prompt", "description", "title")) -> str | None:
    for k in prefer:
        if isinstance(row.get(k), str):
            return k
    return next((k for k, v in row.items() if isinstance(v, str) and len(v) > 8), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Hugging Face dataset id, e.g. owner/name")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=300, help="how many images to keep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image_col", default=None, help="default: first image column")
    ap.add_argument("--caption_col", default=None, help="default: guessed (text / caption / prompt ...)")
    ap.add_argument("--keyword", default=None, help="only keep rows whose caption contains this word (e.g. interior)")
    ap.add_argument("--min_side", type=int, default=384, help="skip images smaller than this")
    ap.add_argument("--scan", type=int, default=20000, help="give up after looking at this many rows")
    a = ap.parse_args()

    from datasets import load_dataset  # imported here so --help works without it

    ds = load_dataset(a.dataset, a.config, split=a.split, streaming=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    caps, kept, seen = {}, 0, 0
    img_col, cap_col = a.image_col, a.caption_col
    for row in ds:
        seen += 1
        if seen > a.scan:
            break
        img_col = img_col or first_image_column(row)
        if img_col is None:
            raise SystemExit(f"No image column found. Columns: {list(row)}. Pass --image_col.")
        cap_col = cap_col or first_text_column(row)
        text = row.get(cap_col) if cap_col else None
        if a.keyword and not (isinstance(text, str) and a.keyword.lower() in text.lower()):
            continue
        im = row[img_col]
        if not isinstance(im, Image.Image) or min(im.size) < a.min_side:
            continue
        name = f"img_{kept:05d}.jpg"
        im.convert("RGB").save(out / name, quality=92)
        if isinstance(text, str):
            caps[name] = text[:200]
        kept += 1
        if kept >= a.n:
            break
    if caps:
        (out / "captions.json").write_text(json.dumps(caps, indent=1))
    print(f"kept {kept} images (looked at {seen} rows) in {out}; captions: {len(caps)}")
    if kept == 0:
        raise SystemExit("Nothing kept: check --keyword / --min_side, or pick another dataset.")


if __name__ == "__main__":
    main()
