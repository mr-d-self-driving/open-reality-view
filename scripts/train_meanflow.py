#!/usr/bin/env python
"""Train the Tesla-style MeanFlow painter (E2): one-step generation conditioned on our textured render and the
previous frame (teacher-forced with the previous real frame + noise; Self Forcing rollouts come next).

  python scripts/train_meanflow.py --data ~/data/rv_painter2 --epochs 6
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.generator.meanflow_painter import MeanFlowPainter  # noqa: E402
from rv.runtime.device import pick_device  # noqa: E402
from rv.runtime.run_dir import make_run_dir  # noqa: E402
from scripts.train_painter import PainterPairs  # noqa: E402


class TemporalPairs(PainterPairs):
    """Painter pair + the previous frame of the same held-out camera (0.1 s earlier)."""

    def __init__(self, root, items, augment):
        super().__init__(root, items, augment)
        self.by_stem = {it["stem"]: it for it in items}

    def __getitem__(self, i):
        s = super().__getitem__(i)
        prev = self.items[i].get("prev")
        if prev and (self.root / f"{prev}_t.jpg").exists():
            p = cv2.cvtColor(cv2.imread(str(self.root / f"{prev}_t.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            if s["target"].shape[-1] != p.shape[1]:
                p = cv2.resize(p, (s["target"].shape[-1], s["target"].shape[-2]))
            p = torch.from_numpy(np.ascontiguousarray(p)).permute(2, 0, 1)
            if self.augment and torch.rand(1).item() < 0.15:  # sometimes no previous frame (first frame / cut)
                p = torch.zeros_like(p)
        else:
            p = torch.zeros_like(s["target"])
        s["prev"] = p
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data/rv_painter2")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lpips", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min_coverage", type=float, default=0.55)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N steps (smoke tests / speed checks)")
    ap.add_argument("--no_render", action="store_true", help="ablation: condition on previous frame only (no 3D)")
    args = ap.parse_args()
    run = make_run_dir("meanflow" + ("_norender" if args.no_render else ""), vars(args))
    log = logging.getLogger("meanflow")
    dev = pick_device()
    root = Path(args.data).expanduser()
    items = [json.loads(l) for l in open(root / "index.jsonl")]
    cov = {it["stem"]: (cv2.imread(str(root / f"{it['stem']}_a.png"), cv2.IMREAD_UNCHANGED) > 128).mean() for it in items}
    items = [it for it in items if cov[it["stem"]] >= args.min_coverage]
    logs = sorted({it["stem"][:8] for it in items})
    val_logs = set(logs[:1])
    tr_items = [it for it in items if it["stem"][:8] not in val_logs]
    if not tr_items:  # smoke test on a single log: train == val (numbers meaningless)
        log.warning("only one log: training on the validation log (smoke test only)")
        tr_items = items
    tr = TemporalPairs(root, tr_items, True)
    va = TemporalPairs(root, [it for it in items if it["stem"][:8] in val_logs], False)
    log.info(f"train {len(tr)} / val {len(va)} pairs, device {dev}")
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, persistent_workers=True, drop_last=True)

    import lpips

    perc = lpips.LPIPS(net="vgg").to(dev).eval()
    for p in perc.parameters():
        p.requires_grad_(False)
    model = MeanFlowPainter().to(dev)
    log.info(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.max_steps or args.epochs * len(tl), pct_start=0.05)

    def cond_of(b):
        rgb, a, d = b["rgb"].to(dev), b["alpha"].to(dev), b["depth"].to(dev)
        if args.no_render:
            rgb, a, d = torch.zeros_like(rgb), torch.zeros_like(a), torch.zeros_like(d)
        return MeanFlowPainter.make_cond(rgb, a, d, b["prev"].to(dev))

    step, t0, hist = 0, time.time(), []
    for ep in range(args.epochs):
        model.train()
        for b in tl:
            y = b["target"].to(dev) * 2 - 1
            wt = b["weight"].to(dev)
            loss_mf, x_hat = model.meanflow_loss(y, cond_of(b))
            y_m = y * wt + x_hat.detach() * (1 - wt)  # hood pixels carry no signal
            lp = perc(x_hat.clamp(-1, 1), y_m).mean()
            loss = loss_mf + args.lpips * lp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
            if step % 50 == 0:
                log.info(f"ep {ep} step {step} mf {loss_mf.item():.4f} lpips {lp.item():.4f} {(time.time() - t0) / step:.2f}s/step")
        # validation: one-step samples (from noise, and Tesla-style from the previous frame + noise)
        model.eval()
        m = {"lpips_render": 0.0, "lpips_noise": 0.0, "lpips_prev": 0.0}
        rows, n = [], 0
        g = torch.Generator(device=dev).manual_seed(0)
        with torch.no_grad():
            for i in range(0, len(va), max(1, len(va) // 30)):
                s = va[i]
                b = {k: v[None] for k, v in s.items()}
                c = cond_of(b)
                y = b["target"].to(dev) * 2 - 1
                x0 = model.sample(c, generator=g)
                x1 = model.sample(c, prev=b["prev"].to(dev) * 2 - 1, tau=0.7, generator=g)
                m["lpips_render"] += perc(b["rgb"].to(dev) * 2 - 1, y).mean().item()
                m["lpips_noise"] += perc(x0, y).mean().item()
                m["lpips_prev"] += perc(x1, y).mean().item()
                n += 1
                if len(rows) < 4:
                    to = lambda t: ((t[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)  # noqa: E731
                    rows.append(np.hstack([to(b["rgb"].to(dev) * 2 - 1), to(x0), to(x1), to(y)]))
        m = {k: v / max(n, 1) for k, v in m.items()}
        hist.append({"epoch": ep, **m})
        log.info(f"epoch {ep} val {m}")
        cv2.imwrite(str(run / f"val_ep{ep}.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        torch.save(model.state_dict(), run / "meanflow.pt")
        (run / "metrics.json").write_text(json.dumps(hist, indent=2))
        if args.max_steps and step >= args.max_steps:
            break
    log.info(f"done: {run}")


if __name__ == "__main__":
    main()
