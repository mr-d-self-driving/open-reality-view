#!/usr/bin/env python
"""Roll our completer out on a sequence of held-out-camera pairs the way it runs live: every frame gets the model's
OWN previous output as its history view (never the previous real photo). Writes a side-by-side video
(render | ours | real photo) and LPIPS per frame; --no_lora gives the untrained starting model for comparison.

  python scripts/eval_rv_fixer.py --pairs ~/rv_data/fixer_pairs/val_wyn_rl --lora runs/<run>/lora.pt --out out.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rv_fixer import MVAttn, Pairs, load_difix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--w", type=int, default=672)
    ap.add_argument("--h", type=int, default=384)
    ap.add_argument("--max", type=int, default=150)
    a = ap.parse_args()
    dev = torch.device("cuda")
    vae, unet, emb, sa, s1a = load_difix(dev)
    from diffusers.models.attention_processor import AttnProcessor2_0
    import lpips

    V = 3
    if a.lora:
        from peft import LoraConfig
        from peft.utils import set_peft_model_state_dict

        unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, target_modules=["to_k", "to_q", "to_v", "to_out.0", "proj_in", "proj_out", "conv1", "conv2"]), adapter_name="rv")
        print(set_peft_model_state_dict(unet, torch.load(a.lora, map_location="cpu"), adapter_name="rv"))
    unet.set_attn_processor({k: (MVAttn(AttnProcessor2_0(), V) if k.endswith("attn1.processor") else AttnProcessor2_0())
                             for k in unet.attn_processors})
    unet.eval()
    lp = lpips.LPIPS(net="vgg").to(dev).eval()
    sf = vae.config.scaling_factor
    tt = torch.tensor([199], device=dev)
    ds = Pairs([str(Path(a.pairs).expanduser())], a.w, a.h, val=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (a.w * 3, a.h))
    prev, l_in, l_out, flick = None, [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(min(len(ds), a.max)):
            v, t, _ = ds[i]
            v, t = v.to(dev), t[None].to(dev)
            v[2] = v[0] if prev is None else prev  # history = own previous output
            z = vae.encode(v * 2 - 1).latent_dist.mode() * sf
            skips = [s_[:1] for s_ in vae.encoder.current_down_blocks]
            eps = unet(z, tt.expand(V), encoder_hidden_states=emb.expand(V, -1, -1), return_dict=False)[0]
            vae.decoder.incoming_skip_acts = skips
            o = ((vae.decode(((z - s1a * eps) / sa)[:1] / sf, return_dict=False)[0] + 1) / 2).float().clamp(0, 1)
            l_in.append(float(lp(v[:1].float() * 2 - 1, t * 2 - 1)))
            l_out.append(float(lp(o * 2 - 1, t * 2 - 1)))
            prev = o[0]
            fr = (torch.cat([v[0].float(), o[0], t[0]], 2).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            vw.write(fr[..., ::-1])
    vw.release()
    n = len(l_out)
    print(f"{n} frames  LPIPS render {np.mean(l_in):.3f} -> rollout {np.mean(l_out):.3f}  (first third {np.mean(l_out[:n // 3]):.3f}, last third {np.mean(l_out[-n // 3:]):.3f})")


if __name__ == "__main__":
    main()
