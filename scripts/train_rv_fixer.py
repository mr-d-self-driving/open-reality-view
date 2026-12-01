#!/usr/bin/env python
"""Train our own one-step diffusion completer ("RV fixer") on held-out-camera pairs.

Data (scripts/run_live.py --hold_out A,B --view_cam A --pairs DIR): the world built WITHOUT cameras A and B, rendered
from camera A's exact pose (holes, smears, missing object sides where no remaining camera looked), next to the photo
camera A really took. The model learns to turn the first into the second, so it has to complete what the map lacks.

Model: starts from nvidia/difix_ref (SD-Turbo, one step, joint self-attention over views). Views per sample:
  0  the render to repair (the only one decoded),
  1  a real photo from the remaining camera looking closest to the target (AVM-style context: real appearance),
  2  the previous frame's result = the model's OWN output for the previous frame (self forcing, as at run time).
Trainable: LoRA on the UNet. Loss: L1 + LPIPS against the photo.

  python scripts/train_rv_fixer.py --pairs ~/rv_data/fixer_pairs --steps 4000 --name rvfixer_v1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_difix(dev, model="nvidia/difix_ref"):
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from huggingface_hub import snapshot_download
    from transformers import CLIPTextModel, CLIPTokenizer
    import diffusers.loaders as dl
    from diffusers.loaders.peft import PeftAdapterMixin

    root = snapshot_download(model, local_files_only=True)
    if not hasattr(dl, "FromOriginalVAEMixin"):
        dl.FromOriginalVAEMixin = dl.FromOriginalModelMixin
    spec = importlib.util.spec_from_file_location("difix_autoencoder_kl", f"{root}/vae/autoencoder_kl.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["difix_autoencoder_kl"] = mod
    spec.loader.exec_module(mod)
    vae_cls = mod.AutoencoderKL if hasattr(mod.AutoencoderKL, "add_adapter") else \
        type("DifixAutoencoderKL", (mod.AutoencoderKL, PeftAdapterMixin), {})
    vae = vae_cls.from_pretrained(root, subfolder="vae").to(dev).eval()
    unet = UNet2DConditionModel.from_pretrained(root, subfolder="unet").to(dev)
    tok = CLIPTokenizer.from_pretrained(root, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(root, subfolder="text_encoder").to(dev).eval()
    ids = tok(["remove degradation"], padding="max_length", max_length=tok.model_max_length, truncation=True,
              return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        emb = te(ids)[0]
    del te
    sch = DDPMScheduler.from_pretrained(root, subfolder="scheduler")
    a = sch.alphas_cumprod[199]
    return vae, unet, emb, float(a.sqrt()), float((1 - a).sqrt())


class MVAttn:
    """Self-attention jointly over the tokens of all views of a sample ((b v) n d -> b (v n) d)."""

    def __init__(self, base, views):
        self.base, self.v = base, views

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kw):
        bv, n, d = hidden_states.shape
        out = self.base(attn, hidden_states.reshape(bv // self.v, self.v * n, d), encoder_hidden_states, attention_mask, temb, **kw)
        return out.reshape(bv, n, d)


class Pairs(torch.utils.data.Dataset):
    def __init__(self, roots, w, h, val=False):
        self.items = []
        for r in roots:
            for j in sorted(Path(r).glob("*.json")):
                st = str(j)[:-5]
                if Path(st + "_render.jpg").exists() and Path(st + "_ref.jpg").exists():
                    self.items.append(st)
        self.w, self.h, self.val = w, h, val

    def __len__(self):
        return len(self.items)

    def _im(self, p):
        a = cv2.imread(p)
        return None if a is None else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        st = self.items[i]
        ren, tgt, ref = self._im(st + "_render.jpg"), self._im(st + "_target.jpg"), self._im(st + "_ref.jpg")
        d, n = Path(st).parent, int(Path(st).name)
        # history view. v1 fed the previous REAL photo: the model learnt to copy it, and fell apart when it had to run
        # on its own previous output. Now the trainer makes the history itself: it runs the model (no gradient) on
        # the previous frame's render and feeds THAT output (self forcing). Here only the previous render is loaded.
        pren = None
        for k in (2, 1, 4):
            q = d / f"{n - k:05d}_render.jpg"
            if q.exists():
                pren = self._im(str(q))
                break
        has_prev = pren is not None and (self.val or random.random() > 0.2)  # sometimes no history (first frame)
        prev = pren if has_prev else ren
        H, W = ren.shape[:2]
        if self.val:
            x0, y0, cw, ch = 0, 0, W, H
        else:  # random crop (same window in all views of this camera; the reference keeps its own framing)
            sc = random.uniform(0.6, 1.0)
            cw, ch = int(W * sc), int(H * sc)
            x0, y0 = random.randint(0, W - cw), random.randint(0, H - ch)
        rs = lambda a, crop=True: cv2.resize(a[y0:y0 + ch, x0:x0 + cw] if crop else a, (self.w, self.h), interpolation=cv2.INTER_AREA)  # noqa: E731
        t = lambda a: torch.from_numpy(a).permute(2, 0, 1).float() / 255  # noqa: E731
        return torch.stack([t(rs(ren)), t(rs(ref, False)), t(rs(prev))]), t(rs(tgt)), torch.tensor(has_prev)


class GramLoss(torch.nn.Module):
    """Style (Gram-matrix) loss on VGG-16 features, as Difix3D+ uses for sharp texture: plain L1 + LPIPS regress to the
    blurry average where the content is a guess; matching feature statistics rewards crisp texture instead."""

    def __init__(self):
        super().__init__()
        import torchvision

        f = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        self.blocks = torch.nn.ModuleList([f[:4], f[4:9], f[9:16], f[16:23]]).requires_grad_(False)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def gram(x):
        b, c, h, w = x.shape
        x = x.reshape(b, c, h * w)
        return x @ x.transpose(1, 2) / (c * h * w)

    def forward(self, a, b):  # 0..1 images
        a, b = (a - self.m) / self.s, (b - self.m) / self.s
        loss = 0.0
        for blk in self.blocks:
            a, b = blk(a), blk(b)
            loss = loss + F.mse_loss(self.gram(a), self.gram(b))
        return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="directories of pairs (each searched recursively one level)")
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--name", default="rvfixer")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--w", type=int, default=672)
    ap.add_argument("--h", type=int, default=384)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lpips", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--duty", type=float, default=0.6)
    ap.add_argument("--gram", type=float, default=0.0, help="weight of the Gram (style) loss; 0 = off")
    ap.add_argument("--init", default=None, help="start from this lora.pt")
    ap.add_argument("--run_dir", default=None, help="fixed run directory; resumes from its ckpt.pt (the thermal guard may kill us)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    run = Path(a.run_dir).expanduser() if a.run_dir else Path("runs") / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.name}"
    run.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(run / "args.json", "w"))
    expand = lambda ds: [str(p) for d in ds for p in ([Path(d).expanduser()] + sorted(Path(d).expanduser().glob("*/"))) if p.is_dir()]  # noqa: E731
    tr = Pairs(expand(a.pairs), a.w, a.h)
    va = Pairs(expand(a.val), a.w, a.h, val=True) if a.val else None
    print(f"train pairs {len(tr)}  val pairs {len(va) if va else 0}", flush=True)
    dl_ = torch.utils.data.DataLoader(tr, batch_size=1, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)

    vae, unet, emb, sa, s1a = load_difix(dev)
    from diffusers.models.attention_processor import AttnProcessor2_0
    from peft import LoraConfig
    import lpips

    V = 3
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0", "proj_in", "proj_out", "conv1", "conv2"]), adapter_name="rv")
    unet.set_attn_processor({k: (MVAttn(AttnProcessor2_0(), V) if k.endswith("attn1.processor") else AttnProcessor2_0())
                             for k in unet.attn_processors})
    unet.enable_gradient_checkpointing()
    params = [p for n, p in unet.named_parameters() if ".rv." in n or "lora" in n.lower() and p.requires_grad]
    for p in params:
        p.requires_grad_(True)
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    lp = lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False)
    gram = GramLoss().to(dev) if a.gram > 0 else None
    if a.init:
        from peft.utils import set_peft_model_state_dict as _set

        _set(unet, torch.load(str(Path(a.init).expanduser()), map_location="cpu"), adapter_name="rv")
    sf = vae.config.scaling_factor
    tt = torch.tensor([199], device=dev)

    def forward(views):  # views B x V x 3 x h x w in 0..1 -> B x 3 x h x w
        B = views.shape[0]
        x = (views.reshape(B * V, *views.shape[2:]) * 2 - 1)
        with torch.no_grad():
            z = vae.encode(x).latent_dist.mode() * sf
            skips = [s_.reshape(B, V, *s_.shape[1:])[:, 0] for s_ in vae.encoder.current_down_blocks]
        eps = unet(z, tt.expand(B * V), encoder_hidden_states=emb.expand(B * V, -1, -1), return_dict=False)[0]
        z0 = ((z - s1a * eps) / sa).reshape(B, V, *z.shape[1:])[:, 0]
        vae.decoder.incoming_skip_acts = skips
        return (vae.decode(z0 / sf, return_dict=False)[0] + 1) / 2

    def self_history(views, has_prev):
        """View 2 arrives as the previous frame's RENDER; replace it by the model's own output for that frame."""
        if not bool(has_prev.any()):
            return views
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pv = torch.stack([views[:, 2], views[:, 1], views[:, 2]], 1)
            po = forward(pv).float().clamp(0, 1)
        views = views.clone()
        views[:, 2] = torch.where(has_prev.to(views.device)[:, None, None, None], po, views[:, 0])
        return views

    def save_val(step):
        if va is None or len(va) == 0:
            return
        unet.eval()
        rows, l_in, l_out = [], [], []
        idx = np.linspace(0, len(va) - 1, 6).astype(int)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in idx:
                v, t, hp = va[int(i)]
                v, t = v[None].to(dev), t[None].to(dev)
                v = self_history(v, hp[None])
                o = forward(v).float().clamp(0, 1)
                l_in.append(float(lp(v[:, 0] * 2 - 1, t * 2 - 1)))
                l_out.append(float(lp(o * 2 - 1, t * 2 - 1)))
                rows.append(torch.cat([v[0, 0], v[0, 1], o[0], t[0]], 2))
        img = (torch.cat(rows, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(str(run / f"val_{step:06d}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"  val step {step}: LPIPS render {np.mean(l_in):.3f} -> ours {np.mean(l_out):.3f}", flush=True)
        unet.train()

    from rv.runtime.thermal import wait_cool

    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

    step, t0, ema = 0, time.time(), None
    if (run / "ckpt.pt").exists():  # resume after a kill
        ck = torch.load(run / "ckpt.pt", map_location="cpu")
        set_peft_model_state_dict(unet, ck["lora"], adapter_name="rv")
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    else:
        save_val(0)
    step0 = step
    unet.train()
    while step < a.steps:
        for views, tgt, hp in dl_:
            ts = time.time()
            wait_cool(print)
            views, tgt = views.to(dev), tgt.to(dev)
            views = self_history(views, hp)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = forward(views)
            out = out.float()
            loss = F.l1_loss(out, tgt) + a.lpips * lp(out * 2 - 1, tgt * 2 - 1).mean()
            if gram is not None:
                lg = gram(out, tgt)
                loss = loss + a.gram * lg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            ema = float(loss) if ema is None else 0.98 * ema + 0.02 * float(loss)
            if step % 25 == 0:
                print(f"step {step}  loss {ema:.4f}  {(time.time() - t0) / (step - step0):.2f} s/step", flush=True)
            if step % 50 == 0:
                torch.save({"lora": get_peft_model_state_dict(unet, adapter_name="rv"), "opt": opt.state_dict(), "step": step}, run / "ckpt.tmp")
                (run / "ckpt.tmp").replace(run / "ckpt.pt")
            if step % a.every == 0 or step == a.steps:
                torch.save(get_peft_model_state_dict(unet, adapter_name="rv"), run / "lora.pt")
                save_val(step)
            if a.duty < 1.0:
                time.sleep((time.time() - ts) * (1 / a.duty - 1))
            if step >= a.steps:
                break
    print("done", run, flush=True)


if __name__ == "__main__":
    main()
