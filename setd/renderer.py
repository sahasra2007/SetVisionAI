"""Inference: sketch + RenderSpec -> photorealistic renders with a (fine-tuned) ControlNet."""
from __future__ import annotations

import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
from PIL import Image

from .device import generator, pick_device, pick_dtype
from .nightgrade import grade_time
from .presets import NEGATIVE, RenderSpec
from .sketch import prepare_conditioning

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Pretrained ControlNets (all take WHITE lines on BLACK, which prepare_conditioning produces).
CONTROLNETS = {
    "scribble": "lllyasviel/sd-controlnet-scribble",    # best for rough hand sketches (default)
    "mlsd": "lllyasviel/control_v11p_sd15_mlsd",        # straight-line layouts: walls, floor plans, architecture
    "lineart": "lllyasviel/control_v11p_sd15_lineart",  # clean line drawings / CAD line renders
    "canny": "lllyasviel/sd-controlnet-canny",          # precise edges (photo-derived sketches)
    "depth": "lllyasviel/sd-controlnet-depth",          # depth maps from the 3D layout (multi-view, video)
}
DEFAULT_CONTROLNET = "scribble"


class Renderer:
    def __init__(self, controlnet: str = DEFAULT_CONTROLNET, base: str = BASE, device: str | None = None):
        self.device = device or pick_device()
        dtype = pick_dtype(self.device)
        cn = ControlNetModel.from_pretrained(CONTROLNETS.get(controlnet, controlnet), torch_dtype=dtype)
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base, controlnet=cn, torch_dtype=dtype, safety_checker=None).to(self.device)
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        if self.device == "mps":
            self.pipe.enable_attention_slicing()  # lowers memory use on Apple GPUs; it slows CUDA GPUs, so not used there

    def enable_reference(self, scale: float = 0.6) -> None:
        """Load an IP-Adapter so a reference image can steer appearance (multi-view consistency)."""
        if not getattr(self, "_ip", False):
            self.pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
            self._ip = True
        self._ip_scale = scale

    def render_cond(self, cond: Image.Image, spec: RenderSpec, n: int = 4, seed: int = 0, steps: int = 25,
                    guidance: float = 7.5, control_scale: float = 1.0, reference: Image.Image | None = None) -> list[Image.Image]:
        """Render from an already-prepared conditioning image (depth map, line drawing, ...)."""
        gens = [generator(seed + i) for i in range(n)]
        kw = {}
        if getattr(self, "_ip", False):  # an adapter is loaded, so diffusers needs an image every call
            self.pipe.set_ip_adapter_scale(self._ip_scale if reference is not None else 0.0)
            kw["ip_adapter_image"] = reference if reference is not None else Image.new("RGB", (224, 224), (128, 128, 128))
        out = self.pipe(
            prompt=[spec.prompt()] * n, negative_prompt=[spec.negative()] * n, image=[cond] * n,
            num_inference_steps=steps, guidance_scale=guidance,
            controlnet_conditioning_scale=control_scale, generator=gens,
            width=cond.width, height=cond.height, **kw,
        )
        # night/dusk: repaint bright window glare as night sky (Stable Diffusion draws daylight in sketched windows)
        return [grade_time(im, spec.time) for im in out.images]

    def render(self, sketch: Image.Image, spec: RenderSpec, n: int = 4, seed: int = 0, steps: int = 25,
               guidance: float = 7.5, control_scale: float = 1.0, max_side: int = 768) -> tuple[list[Image.Image], Image.Image]:
        """Sketch -> renders. Returns (renders, conditioning_image). `control_scale` < 1 gives the model more freedom."""
        cond = prepare_conditioning(sketch, max_side=max_side)
        return self.render_cond(cond, spec, n, seed, steps, guidance, control_scale), cond
