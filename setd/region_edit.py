"""Region-level editing: pick an area (click via SAM, or a box/mask) and re-generate only that area."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image

from .device import generator, pick_device, pick_dtype

INPAINT = "stable-diffusion-v1-5/stable-diffusion-inpainting"


class RegionEditor:
    def __init__(self, inpaint_model: str = INPAINT, sam_checkpoint: str | None = None,
                 sam_type: str = "vit_b", device: str | None = None):
        self.device = device or pick_device()
        dtype = pick_dtype(self.device)
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            inpaint_model, torch_dtype=dtype, safety_checker=None).to(self.device)
        self.sam = None
        if sam_checkpoint:  # optional dependency: pip install segment-anything
            from segment_anything import SamPredictor, sam_model_registry
            self.sam = SamPredictor(sam_model_registry[sam_type](checkpoint=sam_checkpoint).to(self.device))

    def mask_from_points(self, image: Image.Image, points: list[tuple[int, int]]) -> np.ndarray:
        if self.sam is None:
            raise RuntimeError("Pass sam_checkpoint to enable click-to-segment, or use mask_from_box.")
        self.sam.set_image(np.array(image.convert("RGB")))
        masks, scores, _ = self.sam.predict(point_coords=np.array(points), point_labels=np.ones(len(points)),
                                            multimask_output=True)
        return (masks[int(scores.argmax())] * 255).astype(np.uint8)

    @staticmethod
    def mask_from_box(size: tuple[int, int], box: tuple[int, int, int, int]) -> np.ndarray:
        m = np.zeros((size[1], size[0]), np.uint8)
        x0, y0, x1, y1 = box
        m[y0:y1, x0:x1] = 255
        return m

    def edit(self, image: Image.Image, mask: np.ndarray, prompt: str, negative: str = "", grow: int = 12,
             seed: int = 0, steps: int = 30, guidance: float = 7.5) -> Image.Image:
        w, h = image.size
        w8, h8 = w // 8 * 8, h // 8 * 8
        m = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
        out = self.pipe(prompt=prompt, negative_prompt=negative, image=image.resize((w8, h8)),
                        mask_image=Image.fromarray(m).resize((w8, h8)), num_inference_steps=steps,
                        guidance_scale=guidance, generator=generator(seed)).images[0]
        return out.resize((w, h))
