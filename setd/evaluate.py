"""Metrics: layout fidelity (sketch recall/F1), CLIP prompt score, optional FID."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .sketch import canny_lines


def layout_fidelity(sketch_lines: np.ndarray, render: Image.Image, tol: int = 5) -> dict:
    """How well does the render keep the sketch's structure?

    sketch_lines: uint8 map, lines > 0 (white-on-black). Renders contain far more edges
    than a sketch (textures), so `recall` is the headline number; `f1` is a stricter view.
    """
    r = np.array(render.convert("L"))
    sk = cv2.resize(sketch_lines, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ed = canny_lines(r) > 0
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    sk_d = cv2.dilate(sk.astype(np.uint8), ker) > 0
    ed_d = cv2.dilate(ed.astype(np.uint8), ker) > 0
    recall = float((sk & ed_d).sum() / max(sk.sum(), 1))
    precision = float((ed & sk_d).sum() / max(ed.sum(), 1))
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"recall": recall, "precision": precision, "f1": f1}


def clip_score(images: list[Image.Image], prompts: list[str], device: str = "cpu") -> float:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-base-patch32"
    model, proc = CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name)
    with torch.no_grad():
        inp = proc(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True).to(device)
        out = model(**inp)
        sims = torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)
    return float(sims.mean())


def fid(real_dir: str, fake_dir: str, device: str = "cpu") -> float:
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance

    metric = FrechetInceptionDistance(feature=2048).to(device)

    def load(d, real):
        for p in sorted(Path(d).glob("*.png")) + sorted(Path(d).glob("*.jpg")):
            im = Image.open(p).convert("RGB").resize((299, 299))
            t = torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].to(device)
            metric.update(t, real=real)

    load(real_dir, True)
    load(fake_dir, False)
    return float(metric.compute())


def main():
    ap = argparse.ArgumentParser(description="Evaluate renders against their sketches.")
    ap.add_argument("--sketch_dir", required=True, help="conditioning images (white-on-black)")
    ap.add_argument("--render_dir", required=True, help="renders with the same file names")
    ap.add_argument("--prompts", help="optional JSON {filename: prompt} for CLIP score")
    ap.add_argument("--real_dir", help="optional real set photos for FID")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    rows = []
    for p in sorted(Path(a.render_dir).iterdir()):
        s = Path(a.sketch_dir) / p.name
        if s.exists() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            sk = np.array(Image.open(s).convert("L"))
            rows.append((p.name, layout_fidelity(sk, Image.open(p))))
    summary = {k: float(np.mean([r[1][k] for r in rows])) for k in ("recall", "precision", "f1")} if rows else {}
    summary["n"] = len(rows)
    if a.prompts and rows:
        prompts = json.loads(Path(a.prompts).read_text())
        names = [n for n, _ in rows if n in prompts]
        summary["clip_score"] = clip_score([Image.open(Path(a.render_dir) / n) for n in names],
                                           [prompts[n] for n in names], a.device)
    if a.real_dir:
        summary["fid"] = fid(a.real_dir, a.render_dir, a.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
