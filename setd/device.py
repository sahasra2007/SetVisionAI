"""Pick the best compute device: NVIDIA GPU (cuda) > Apple Silicon (mps) > cpu.
Override the precision with SETD_DTYPE=fp16|fp32|bf16 (fp32 is the safe fallback if you see black images on a Mac)."""
import os


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str):
    import torch

    env = os.environ.get("SETD_DTYPE")
    if env:
        return {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[env]
    return torch.float16 if device in ("cuda", "mps") else torch.float32


def generator(seed: int):
    """CPU generator: reproducible and accepted by diffusers on every device."""
    import torch

    return torch.Generator("cpu").manual_seed(seed)
