"""One render -> depth -> 2.5D parallax video (and optional relief mesh).

  python scripts/image_to_video.py --image render.png --out walk.mp4 --mode dolly --frames 72 --mesh relief.obj
Downloads a pretrained depth model on first run. Subtle camera moves only.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.depth3d import estimate_depth, relief_obj  # noqa: E402
from setd.video import parallax_frames, write_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="parallax.mp4")
    ap.add_argument("--mode", choices=["orbit", "dolly"], default="orbit")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--amount", type=float, default=0.03)
    ap.add_argument("--mesh", help="also write a relief .obj (with .mtl/.png)")
    a = ap.parse_args()
    img = Image.open(a.image).convert("RGB")
    depth = estimate_depth(img)
    write_video(parallax_frames(img, depth, a.frames, a.mode, a.amount), a.out)
    if a.mesh:
        relief_obj(img, depth, a.mesh)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
