#!/usr/bin/env python
"""Train the AVM-style context painter (E3) or the pure no-3D baseline (E4).

E3: textured render of the held-out camera + the 6 other cameras' frames at the same tick (Plücker rays in the
    target frame) -> the real held-out photo. "Reconstruct what the context supports, imagine the rest."
E4: same model, render inputs zeroed (--no_render): the model only sees the context frames + target camera rays,
    i.e. Tesla's/AVM's bet without our explicit 3D. Measures what the 3D path buys.

Data: scripts/prep_painter_dataset.py --save_context (adds <stem>_c<j>.jpg + <stem>_ctx.npz).

  python scripts/train_context_painter.py --data ~/data/rv_painter2 --epochs 8            # E3
  python scripts/train_context_painter.py --data ~/data/rv_painter2 --epochs 8 --no_render  # E4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.runtime.device import pick_device  # noqa: E402
from rv.generator.context_painter import ContextPainter  # noqa: E402
from rv.generator.painter import PatchDiscriminator, Painter  # noqa: E402
from rv.runtime.run_dir import make_run_dir  # noqa: E402
from scripts.train_painter import PainterPairs  # noqa: E402


class ContextPairs(PainterPairs):
    """Painter pairs + context frames. No horizontal flip (would break the ray geometry)."""

    def __init__(self, root: Path, items: list[dict], augment: bool, n_ctx: int = 6, scale: float = 1.0):
        super().__init__(root, items, augment)
        self.n_ctx, self.scale = n_ctx, scale

    def __getitem__(self, i):
        flip = self.augment
        self.augment = False  # base class: no flip, no holes; holes are punched below
        s = super().__getitem__(i)
        self.augment = flip
        if flip:  # extra disocclusion holes, as in the painter trainer
            a = s["alpha"][0].numpy()
            m = np.zeros(a.shape, np.uint8)
            for _ in range(np.random.randint(0, 6)):
                c = (np.random.randint(0, a.shape[1]), np.random.randint(0, a.shape[0]))
                cv2.ellipse(m, c, (np.random.randint(10, 80), np.random.randint(10, 60)), np.random.randint(0, 180), 0, 360, 1, -1)
            m = torch.from_numpy(m.astype(bool))
            for k in ("rgb", "alpha", "depth"):
                s[k] = s[k].clone()
                s[k][:, m] = 0
        b = self.root / self.items[i]["stem"]
        z = np.load(f"{b}_ctx.npz")
        ctx = [cv2.cvtColor(cv2.imread(f"{b}_c{j}.jpg"), cv2.COLOR_BGR2RGB) for j in range(self.n_ctx)]
        s["ctx"] = torch.from_numpy(np.stack(ctx)).permute(0, 3, 1, 2).float() / 255
        s["K_c"] = torch.from_numpy(z["K"][: self.n_ctx])
        s["T_t_c"] = torch.from_numpy(z["T"][: self.n_ctx])
        s["K_t"] = torch.from_numpy(z["K_t"])
        if self.scale != 1.0:  # fast-iteration resolution: target images + intrinsics scaled together
            for k in ("rgb", "target", "weight", "alpha"):
                s[k] = F.interpolate(s[k][None], scale_factor=self.scale, mode="area")[0]
            s["depth"] = F.interpolate(s["depth"][None], scale_factor=self.scale, mode="nearest")[0]
            s["K_t"] = s["K_t"].clone()
            s["K_t"][:2] *= self.scale
        return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data/rv_painter2")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lpips", type=float, default=0.6)
    ap.add_argument("--min_coverage", type=float, default=0.55)
    ap.add_argument("--ch", default="64,128,256")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gan", type=float, default=0.0)
    ap.add_argument("--gan_start_epoch", type=int, default=2)
    ap.add_argument("--no_render", action="store_true", help="E4: zero the render inputs (context frames only)")
    ap.add_argument("--scale", type=float, default=1.0, help="target resolution scale (0.5 = 256x192, fast iteration)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N steps (smoke tests)")
    args = ap.parse_args()
    run = make_run_dir("ctxpainter_e4" if args.no_render else "ctxpainter_e3", vars(args))
    log = logging.getLogger("ctxpainter")
    dev = pick_device()
    root = Path(args.data).expanduser()
    items = [json.loads(line) for line in open(root / "index.jsonl")]
    items = [it for it in items if (root / f"{it['stem']}_ctx.npz").exists()]
    # same filter as the painter so E3/E4 numbers are comparable with painter v2 (E4 ignores the render anyway)
    cov = {it["stem"]: (cv2.imread(str(root / f"{it['stem']}_a.png"), cv2.IMREAD_UNCHANGED) > 128).mean() for it in items}
    n0 = len(items)
    items = [it for it in items if cov[it["stem"]] >= args.min_coverage]
    log.info(f"kept {len(items)}/{n0} pairs with context and render coverage >= {args.min_coverage}")
    logs = sorted({it["stem"][:8] for it in items})
    val_logs = set(logs[:1])  # same split rule as train_painter.py
    tr_items = [it for it in items if it["stem"][:8] not in val_logs]
    if not tr_items:  # smoke test on a single log: train == val (numbers meaningless)
        log.warning("only one log: training on the validation log (smoke test only)")
        tr_items = items
    tr = ContextPairs(root, tr_items, True, scale=args.scale)
    va = ContextPairs(root, [it for it in items if it["stem"][:8] in val_logs], False, scale=args.scale)
    log.info(f"train {len(tr)} pairs, val {len(va)} pairs, mode {'E4 no-render' if args.no_render else 'E3 render+context'}")
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, persistent_workers=True,
                    drop_last=True, pin_memory=True)

    import lpips

    perc = lpips.LPIPS(net="vgg").to(dev).eval()
    for p in perc.parameters():
        p.requires_grad_(False)
    ch = tuple(int(c) for c in args.ch.split(","))
    model = ContextPainter(ch=ch, dim=args.dim, depth=args.depth).to(dev)
    (run / "ctx_painter_cfg.json").write_text(json.dumps({"ch": ch, "dim": args.dim, "depth": args.depth,
                                                          "no_render": args.no_render}))
    log.info(f"context painter params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    disc = PatchDiscriminator().to(dev) if args.gan > 0 else None
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999)) if disc is not None else None
    total = args.max_steps or args.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.05)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def forward(b):
        x = Painter.make_input(b["rgb"].to(dev), b["alpha"].to(dev), b["depth"].to(dev))
        if args.no_render:
            x = torch.zeros_like(x)
        return model(x, b["K_t"].to(dev), b["ctx"].to(dev), b["K_c"].to(dev), b["T_t_c"].to(dev)).float()

    hist, step, t0 = [], 0, time.time()
    for ep in range(args.epochs):
        model.train()
        for b in tl:
            with torch.autocast(**amp):
                out = forward(b)
            y = b["target"].to(dev)
            wt = b["weight"].to(dev)
            l1 = ((out - y).abs() * wt).sum() / (wt.sum() * 3 + 1e-6)
            y_m = y * wt + out.detach() * (1 - wt)
            with torch.autocast(**amp):
                lp = perc(out * 2 - 1, y_m * 2 - 1).mean().float()
            loss = l1 + args.lpips * lp
            use_gan = disc is not None and ep >= args.gan_start_epoch
            if use_gan:
                adv = -disc(out).mean()
                loss = loss + args.gan * adv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if use_gan:
                d_loss = F.relu(1 - disc(y_m)).mean() + F.relu(1 + disc(out.detach())).mean()
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                log.info(f"ep {ep} step {step} l1 {l1.item():.4f} lpips {lp.item():.4f} {(time.time() - t0) / step:.2f}s/step")
            if args.max_steps and step >= args.max_steps:
                break
        # validation on the held-out log: model vs raw textured render, against the real held-out camera
        model.eval()
        m = {"l1_render": 0.0, "l1_model": 0.0, "lpips_render": 0.0, "lpips_model": 0.0}
        rows, idxs = [], list(range(0, len(va), max(1, len(va) // 40)))
        with torch.no_grad(), torch.autocast(**amp):
            for k, i in enumerate(idxs):
                s = va[i]
                bb = {key: v[None] for key, v in s.items()}
                out = forward(bb)
                y, r = s["target"][None].to(dev), s["rgb"][None].to(dev)
                m["l1_render"] += (r - y).abs().mean().item()
                m["l1_model"] += (out - y).abs().mean().item()
                m["lpips_render"] += perc(r * 2 - 1, y * 2 - 1).mean().item()
                m["lpips_model"] += perc(out * 2 - 1, y * 2 - 1).mean().item()
                if len(rows) < 4 and k % max(1, len(idxs) // 4) == 0:
                    to = lambda t: (t[0].float().permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)  # noqa: E731
                    rows.append(np.hstack([to(r), to(out), to(y)]))
        m = {key: v / max(1, len(idxs)) for key, v in m.items()}
        hist.append({"epoch": ep, "step": step, **m})
        log.info(f"epoch {ep} val {m}")
        if rows:  # render | model | real
            cv2.imwrite(str(run / f"val_ep{ep}.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        torch.save(model.state_dict(), run / "ctx_painter.pt")
        (run / "metrics.json").write_text(json.dumps(hist, indent=2))
        if args.max_steps and step >= args.max_steps:
            break
    log.info(f"done: {run}")


if __name__ == "__main__":
    main()
