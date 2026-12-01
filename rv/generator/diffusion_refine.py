"""Final pass with a fast pretrained img2img diffusion model (SD-Turbo class, one step).

Pretrained on billions of real photos, it supplies the photorealism prior our small painters can't learn.
Global use repaints real detail (signs, murals) and hallucinates at higher strength, so the default is
MASKED: only pixels no real camera observed are taken from the diffusion output; camera-confirmed pixels stay
exactly as photographed. License: stabilityai/sd-turbo is non-commercial research; swap for a commercially
licensed one-step model before monetized use.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class DiffusionRefiner:
    def __init__(self, device: torch.device, model: str = "stabilityai/sd-turbo", width: int = 1024, height: int = 576,
                 strength: float = 0.5, prompt: str = "a sharp realistic photo of a street, cars, buildings, road markings, daylight, high detail"):
        from diffusers import AutoPipelineForImage2Image

        self.pipe = AutoPipelineForImage2Image.from_pretrained(model, dtype=torch.float16, variant="fp16").to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.dev, self.w, self.h, self.strength, self.prompt = device, width, height, strength, prompt
        self.gen = torch.Generator(device="cpu").manual_seed(0)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor, observed: torch.Tensor | None, feather: int = 9) -> torch.Tensor:
        """img H x W x 3 (0..1, GPU), observed H x W (1 = real photo pixel) -> refined H x W x 3."""
        from PIL import Image

        H, W = img.shape[:2]
        small = F.interpolate(img.permute(2, 0, 1)[None], size=(self.h, self.w), mode="bilinear", align_corners=False)
        pil = Image.fromarray((small[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        steps = int(np.ceil(1 / self.strength))
        self.gen.manual_seed(0)  # same noise every frame: unseen areas don't shimmer from frame to frame
        out = self.pipe(self.prompt, image=pil, strength=self.strength, num_inference_steps=steps, guidance_scale=0.0,
                        generator=self.gen).images[0]
        gen = torch.from_numpy(np.asarray(out)).to(img.device).float().permute(2, 0, 1)[None] / 255
        gen = F.interpolate(gen, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        if observed is None:
            return gen
        m = observed[None, None].float()
        m = -F.max_pool2d(-m, feather, 1, feather // 2)  # shrink the kept region a little ...
        m = F.avg_pool2d(m, feather, 1, feather // 2)[0, 0, ..., None]  # ... and feather the seam
        return img * m + gen * (1 - m)
