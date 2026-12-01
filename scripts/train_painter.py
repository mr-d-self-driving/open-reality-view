#!/usr/bin/env python
"""Train the painter: held-out-camera render of the reconstruction -> real photo (L1 + LPIPS).

  python scripts/train_painter.py --data ~/data/rv_painter --epochs 10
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.runtime.device import pick_device  # noqa: E402
from rv.generator.painter import PatchDiscriminator, Painter  # noqa: E402
from rv.runtime.run_dir import make_run_dir  # noqa: E402


def ego_masks(H: int = 384, W: int = 512) -> dict:
    """Per held-out camera: pixels showing our own car body (hood/trunk) -> excluded from the loss, so the
    painter never learns to draw a hood into holes. AV2 rigs are near-identical; demo-log calibration."""
    from rv.data.av2_log import AV2Log
    from rv.splat.learned_source import ego_mask_grid

    import os

    log = AV2Log(os.environ.get("RV_AV2_DEMO_LOG", "~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"))
    out = {}
    for cam, c in log.calib.items():
        m = ego_mask_grid(log.scaled_K(cam, W, H), c.T_ego_cam, H, W).astype(np.uint8)
        out[cam] = cv2.dilate(m, np.ones((15, 15), np.uint8)).astype(bool)
    return out


class PainterPairs(Dataset):
    def __init__(self, root: Path, items: list[dict], augment: bool):
        self.root, self.items, self.augment = root, items, augment
        self.ego = ego_masks()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        b = self.root / self.items[i]["stem"]
        rgb = cv2.cvtColor(cv2.imread(f"{b}_r.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        a = cv2.imread(f"{b}_a.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
        d = cv2.imread(f"{b}_d.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 256
        t = cv2.cvtColor(cv2.imread(f"{b}_t.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        w = (~self.ego[self.items[i]["held"]]).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                rgb, a, d, t, w = rgb[:, ::-1], a[:, ::-1], d[:, ::-1], t[:, ::-1], w[:, ::-1]
            # punch extra holes so the painter learns to fill disocclusions (as seen from the chase cam)
            m = np.zeros(a.shape, np.uint8)
            for _ in range(np.random.randint(0, 6)):
                c = (np.random.randint(0, a.shape[1]), np.random.randint(0, a.shape[0]))
                cv2.ellipse(m, c, (np.random.randint(10, 80), np.random.randint(10, 60)), np.random.randint(0, 180), 0, 360, 1, -1)
            m = m.astype(bool)
            rgb, a, d = rgb.copy(), a.copy(), d.copy()
            rgb[m], a[m], d[m] = 0, 0, 0
        f = lambda x: torch.from_numpy(np.ascontiguousarray(x))  # noqa: E731
        return {"rgb": f(rgb).permute(2, 0, 1), "alpha": f(a)[None], "depth": f(d)[None], "target": f(t).permute(2, 0, 1),
                "weight": f(w)[None]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data/rv_painter")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lpips", type=float, default=0.6)
    ap.add_argument("--min_coverage", type=float, default=0.55)
    ap.add_argument("--ch", default="32,64,128,256")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gan", type=float, default=0.0, help="adversarial loss weight (0 = off)")
    ap.add_argument("--gan_start_epoch", type=int, default=2)
    args = ap.parse_args()
    run = make_run_dir("painter", vars(args))
    log = logging.getLogger("painter")
    dev = pick_device()
    root = Path(args.data).expanduser()
    items = [json.loads(l) for l in open(root / "index.jsonl")]
    # drop pairs whose render barely covers the held-out view (nothing to learn but hallucination)
    cov = {it["stem"]: (cv2.imread(str(root / f"{it['stem']}_a.png"), cv2.IMREAD_UNCHANGED) > 128).mean() for it in items}
    n0 = len(items)
    items = [it for it in items if cov[it["stem"]] >= args.min_coverage]
    log.info(f"kept {len(items)}/{n0} pairs with render coverage >= {args.min_coverage}")
    logs = sorted({it["stem"][:8] for it in items})
    val_logs = set(logs[:1])
    tr = PainterPairs(root, [it for it in items if it["stem"][:8] not in val_logs], True)
    va = PainterPairs(root, [it for it in items if it["stem"][:8] in val_logs], False)
    log.info(f"train {len(tr)} pairs, val {len(va)} pairs")
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, persistent_workers=True, drop_last=True)

    import lpips

    perc = lpips.LPIPS(net="vgg").to(dev).eval()
    for p in perc.parameters():
        p.requires_grad_(False)
    ch = tuple(int(c) for c in args.ch.split(","))
    model = Painter(ch=ch).to(dev)
    (run / "painter_cfg.json").write_text(json.dumps({"ch": ch}))
    log.info(f"painter params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    disc = PatchDiscriminator().to(dev) if args.gan > 0 else None
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999)) if disc is not None else None
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tl), pct_start=0.05)
    hist, step, t0 = [], 0, time.time()
    for ep in range(args.epochs):
        model.train()
        for b in tl:
            x = Painter.make_input(b["rgb"].to(dev), b["alpha"].to(dev), b["depth"].to(dev))
            y = b["target"].to(dev)
            out = model(x)
            wt = b["weight"].to(dev)
            l1 = ((out - y).abs() * wt).sum() / (wt.sum() * 3 + 1e-6)
            y_m = y * wt + out.detach() * (1 - wt)  # hood pixels: no perceptual signal either
            lp = perc(out * 2 - 1, y_m * 2 - 1).mean()
            loss = l1 + args.lpips * lp
            use_gan = disc is not None and ep >= args.gan_start_epoch
            if use_gan:  # hinge GAN: generator wants the discriminator to call its output real
                adv = -disc(out).mean()
                loss = loss + args.gan * adv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if use_gan:
                d_loss = F.relu(1 - disc(y_m)).mean() + F.relu(1 + disc(out.detach())).mean()
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                g = f" adv {adv.item():.3f} d {d_loss.item():.3f}" if use_gan else ""
                log.info(f"ep {ep} step {step} l1 {l1.item():.4f} lpips {lp.item():.4f}{g} {(time.time() - t0) / step:.2f}s/step")
        # validation: painter vs raw render, against the real held-out camera
        model.eval()
        m = {"l1_render": 0.0, "l1_painter": 0.0, "lpips_render": 0.0, "lpips_painter": 0.0}
        rows = []
        with torch.no_grad():
            for i in range(0, len(va), max(1, len(va) // 40)):
                s = va[i]
                x = Painter.make_input(s["rgb"][None].to(dev), s["alpha"][None].to(dev), s["depth"][None].to(dev))
                out = model(x)
                y = s["target"][None].to(dev)
                r = s["rgb"][None].to(dev)
                m["l1_render"] += (r - y).abs().mean().item()
                m["l1_painter"] += (out - y).abs().mean().item()
                m["lpips_render"] += perc(r * 2 - 1, y * 2 - 1).mean().item()
                m["lpips_painter"] += perc(out * 2 - 1, y * 2 - 1).mean().item()
                if len(rows) < 4 and i % (max(1, len(va) // 4)) < max(1, len(va) // 40):
                    to = lambda t: (t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)  # noqa: E731
                    rows.append(np.hstack([to(r), to(out), to(y)]))
        n = len(range(0, len(va), max(1, len(va) // 40)))
        m = {k: v / n for k, v in m.items()}
        hist.append({"epoch": ep, **m})
        log.info(f"epoch {ep} val {m}")
        if rows:
            cv2.imwrite(str(run / f"val_ep{ep}.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        torch.save(model.state_dict(), run / "painter.pt")
        (run / "metrics.json").write_text(json.dumps(hist, indent=2))
    log.info(f"done: {run}")


if __name__ == "__main__":
    main()
