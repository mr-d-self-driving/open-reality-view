"""Our own one-step completer (scripts/train_rv_fixer.py): nvidia/difix_ref + our LoRA, three views attended jointly:
the render to repair, a real photo from the camera looking closest to the virtual view, and the model's own previous
output (history). Same call shape as DifixRefiner plus the two extra views."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


class RVFixer:
    def __init__(self, device: torch.device, lora: str, width: int = 1024, height: int = 576, rank: int = 32):
        from diffusers.models.attention_processor import AttnProcessor2_0
        from peft import LoraConfig
        from peft.utils import set_peft_model_state_dict
        from train_rv_fixer import MVAttn, load_difix

        self.vae, self.unet, self.emb, self.sa, self.s1a = load_difix(device)
        self.unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=["to_k", "to_q", "to_v", "to_out.0", "proj_in", "proj_out", "conv1", "conv2"]), adapter_name="rv")
        set_peft_model_state_dict(self.unet, torch.load(str(Path(lora).expanduser()), map_location="cpu"), adapter_name="rv")
        self.unet.set_attn_processor({k: (MVAttn(AttnProcessor2_0(), 3) if k.endswith("attn1.processor") else AttnProcessor2_0())
                                      for k in self.unet.attn_processors})
        self.unet.eval()
        self.w, self.h, self.dev = width, height, device
        self.sf = self.vae.config.scaling_factor
        self.t = torch.tensor([199], device=device)
        self.prev = None

    @torch.no_grad()
    def __call__(self, img: torch.Tensor, observed: torch.Tensor | None = None, feather: int = 9,
                 ref: torch.Tensor | None = None) -> torch.Tensor:
        """img H x W x 3 (0..1); ref H' x W' x 3 real photo (or None: the render itself); history is kept inside."""
        from rv.runtime.thermal import ensure_headroom

        ensure_headroom(15.0)
        H, W = img.shape[:2]
        rs = lambda a: F.interpolate(a.permute(2, 0, 1)[None].float(), size=(self.h, self.w), mode="area")[0]  # noqa: E731
        x = rs(img)
        v = torch.stack([x, x if ref is None else rs(ref), x if self.prev is None else self.prev])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.vae.encode(v * 2 - 1).latent_dist.mode() * self.sf
            skips = [s_[:1] for s_ in self.vae.encoder.current_down_blocks]
            eps = self.unet(z, self.t.expand(3), encoder_hidden_states=self.emb.expand(3, -1, -1), return_dict=False)[0]
            self.vae.decoder.incoming_skip_acts = skips
            o = ((self.vae.decode(((z - self.s1a * eps) / self.sa)[:1] / self.sf, return_dict=False)[0] + 1) / 2).float().clamp(0, 1)
        self.prev = o[0]
        out = F.interpolate(o, size=(H, W), mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
        if observed is None:
            return out
        m = observed[None, None].float()
        m = -F.max_pool2d(-m, feather, 1, feather // 2)
        m = F.avg_pool2d(m, feather, 1, feather // 2)[0, 0, ..., None]
        return img * m + out * (1 - m)
