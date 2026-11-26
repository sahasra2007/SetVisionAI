"""Video helpers: write MP4, and 2.5D "parallax" fly-throughs from a single render + depth map."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def write_video(frames, path, fps: int = 24, h264: bool = True) -> None:
    """frames: list of RGB uint8 arrays (same size). Writes an MP4; re-encodes to H.264 with ffmpeg when it is
    installed, because web browsers can not play OpenCV's default codec."""
    path = Path(path)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("could not open the video writer (OpenCV lacks an MP4 encoder?)")
    for f in frames:
        vw.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
    vw.release()
    if h264 and shutil.which("ffmpeg"):
        tmp = path.with_suffix(".raw.mp4")
        os.replace(path, tmp)
        ok = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                             "-crf", "20", str(path)]).returncode == 0
        if ok:
            tmp.unlink()
        else:
            os.replace(tmp, path)  # keep the playable-in-players original


def parallax_frames(image: Image.Image, depth: np.ndarray, n: int = 48, mode: str = "orbit",
                    amount: float = 0.03) -> list[np.ndarray]:
    """Fake camera motion from one image. depth: float array, 1 = near, 0 = far (any size).

    mode "orbit": camera slides sideways and back (near things shift more).
    mode "dolly": camera pushes in (near things grow more). Keep `amount` small (0.02-0.05);
    large values tear the image because nothing behind objects is known."""
    img = np.array(image.convert("RGB"))
    h, w = img.shape[:2]
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    frames = []
    for i in range(n):
        t = i / max(n - 1, 1)
        if mode == "orbit":
            shift = amount * w * np.sin(2 * np.pi * t) * (d - 0.5) * 2
            mx, my = xs - shift, ys
        elif mode == "dolly":
            s = 1.0 + amount * 4 * t * d  # per-pixel zoom
            mx, my = w / 2 + (xs - w / 2) / s, h / 2 + (ys - h / 2) / s
        else:
            raise ValueError(mode)
        frames.append(cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT))
    return frames
