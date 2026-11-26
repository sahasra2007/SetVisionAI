"""Fine-tune a ControlNet on sketch/photo pairs (Stable Diffusion 1.5 backbone).

  accelerate launch scripts/train_controlnet.py --data data/pairs --out runs/cn1 \
      --init_controlnet lllyasviel/sd-controlnet-canny --steps 5000 --batch 4 --mixed_precision fp16

Starting from the canny ControlNet converges far faster than training from scratch.
Needs a GPU (>= 16 GB recommended; add --grad_ckpt to save memory).
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"


class PairDataset(Dataset):
    def __init__(self, root, tokenizer, size=512, caption_dropout=0.1):
        self.root, self.tok, self.drop = Path(root), tokenizer, caption_dropout
        self.rows = [json.loads(l) for l in (self.root / "metadata.jsonl").read_text().splitlines() if l.strip()]
        self.img_t = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor(),
                                         transforms.Normalize([0.5], [0.5])])
        self.cond_t = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        text = "" if random.random() < self.drop else r["text"]  # enables classifier-free guidance
        ids = self.tok(text, max_length=self.tok.model_max_length, padding="max_length", truncation=True,
                       return_tensors="pt").input_ids[0]
        return {"pixel_values": self.img_t(Image.open(self.root / r["image"]).convert("RGB")),
                "cond": self.cond_t(Image.open(self.root / r["conditioning_image"]).convert("RGB")),
                "input_ids": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--init_controlnet", default=None, help="HF id or dir; default: copy of the UNet encoder")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--mixed_precision", default="fp16", choices=["no", "fp16", "bf16"])
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.mixed_precision == "fp16" and torch.backends.mps.is_available() and not torch.cuda.is_available():
        a.mixed_precision = "no"  # fp16 mixed precision is not supported on Apple GPUs
    acc = Accelerator(gradient_accumulation_steps=a.grad_accum, mixed_precision=a.mixed_precision)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    tok = CLIPTokenizer.from_pretrained(a.base, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(a.base, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(a.base, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(a.base, subfolder="unet")
    sched = DDPMScheduler.from_pretrained(a.base, subfolder="scheduler")
    cn = ControlNetModel.from_pretrained(a.init_controlnet) if a.init_controlnet else ControlNetModel.from_unet(unet)
    if a.grad_ckpt:
        cn.enable_gradient_checkpointing()

    for m in (text_enc, vae, unet):
        m.requires_grad_(False).eval()
    cn.train()

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32}[a.mixed_precision]
    text_enc.to(acc.device, dtype)
    vae.to(acc.device, dtype)
    unet.to(acc.device, dtype)

    opt = torch.optim.AdamW(cn.parameters(), lr=a.lr, weight_decay=1e-2)
    dl = DataLoader(PairDataset(a.data, tok, a.size), batch_size=a.batch, shuffle=True, num_workers=4, drop_last=True)
    cn, opt, dl = acc.prepare(cn, opt, dl)

    step, bar = 0, tqdm(total=a.steps, disable=not acc.is_local_main_process)
    while step < a.steps:
        for batch in dl:
            with acc.accumulate(cn):
                with torch.no_grad():
                    lat = vae.encode(batch["pixel_values"].to(dtype)).latent_dist.sample() * vae.config.scaling_factor
                    enc = text_enc(batch["input_ids"])[0]
                noise = torch.randn_like(lat)
                t = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=lat.device).long()
                noisy = sched.add_noise(lat, noise, t)
                down, mid = cn(noisy, t, encoder_hidden_states=enc, controlnet_cond=batch["cond"], return_dict=False)
                # No torch.no_grad() here: gradients must flow back through the frozen UNet
                # (its weights have requires_grad=False) into the ControlNet residuals.
                pred = unet(noisy, t, encoder_hidden_states=enc,
                            down_block_additional_residuals=[d.to(dtype) for d in down],
                            mid_block_additional_residual=mid.to(dtype)).sample
                loss = F.mse_loss(pred.float(), noise.float())
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(cn.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if acc.sync_gradients:
                step += 1
                bar.update(1)
                bar.set_postfix(loss=f"{loss.item():.4f}")
                if acc.is_main_process and step % a.save_every == 0:
                    acc.unwrap_model(cn).save_pretrained(Path(a.out) / f"step-{step}")
                if step >= a.steps:
                    break
    if acc.is_main_process:
        acc.unwrap_model(cn).save_pretrained(Path(a.out) / "final")


if __name__ == "__main__":
    main()
