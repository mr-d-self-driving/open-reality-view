#!/usr/bin/env python
"""Train the photos-only geometry net (depth + moving-object mask) on prepared AV2 samples.

  python scripts/train_geometry.py --data ~/data/rv_depth --epochs 6
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.data.depth_dataset import DepthSamples  # noqa: E402
from rv.encoder.geometry_net import GeometryNet  # noqa: E402
from rv.runtime.run_dir import make_run_dir  # noqa: E402


class OrientationBatches(Sampler):
    """Batches never mix portrait and landscape images (different tensor shapes)."""

    def __init__(self, ds: DepthSamples, batch: int, shuffle: bool):
        self.groups = [[i for i, d in enumerate(ds.items) if (d["h"] > d["w"]) == p] for p in (False, True)]
        self.batch, self.shuffle = batch, shuffle

    def __iter__(self):
        batches = []
        for g in self.groups:
            g = g[:]
            if self.shuffle:
                random.shuffle(g)
            batches += [g[i : i + self.batch] for i in range(0, len(g), self.batch)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return sum((len(g) + self.batch - 1) // self.batch for g in self.groups)


def losses(depth, dyn_logit, gt, label):
    m = gt > 0.5
    g = torch.log(depth[m].clamp(min=1e-3)) - torch.log(gt[m])
    silog = torch.sqrt((g ** 2).mean() - 0.85 * g.mean() ** 2 + 1e-8)
    l1 = g.abs().mean()
    lm = label > 0
    bce = F.binary_cross_entropy_with_logits(dyn_logit[lm], (label[lm] == 2).float(), pos_weight=torch.tensor(5.0, device=gt.device))
    return silog + 0.5 * l1 + 0.2 * bce, {"silog": silog.item(), "l1log": l1.item(), "bce": bce.item()}


@torch.no_grad()
def evaluate(model, loader, dev, max_batches=60):
    model.eval()
    absrel, d1, n, tp, fp, fn = 0.0, 0.0, 0, 0, 0, 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        depth, dyn = model(b["image"].to(dev), b["fx"].to(dev))
        gt, lab = b["depth"].to(dev), b["label"].to(dev)
        m = gt > 0.5
        r = depth[m] / gt[m]
        absrel += (r - 1).abs().sum().item()
        d1 += (torch.maximum(r, 1 / r) < 1.25).sum().item()
        n += int(m.sum())
        lm = lab > 0
        pred, true = dyn[lm] > 0, lab[lm] == 2
        tp += int((pred & true).sum())
        fp += int((pred & ~true).sum())
        fn += int((~pred & true).sum())
    model.train()
    return {"absrel": absrel / max(n, 1), "d1": d1 / max(n, 1), "dyn_iou": tp / max(tp + fp + fn, 1)}


def visual(model, ds, dev, path, idx=(10, 200, 400)):
    model.eval()
    rows = []
    with torch.no_grad():
        for i in idx:
            s = ds[i % len(ds)]
            depth, dyn = model(s["image"][None].to(dev), s["fx"][None].to(dev))
            img = (s["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            d = cv2.applyColorMap((255 * np.clip(depth[0].cpu().numpy() / 40, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)
            m = img.copy()
            m[torch.sigmoid(dyn[0]).cpu().numpy() > 0.5] = (255, 0, 255)
            row = np.hstack([cv2.cvtColor(img, cv2.COLOR_RGB2BGR), d, cv2.cvtColor(m, cv2.COLOR_RGB2BGR)])
            rows.append(cv2.resize(row, (1554, int(row.shape[0] * 1554 / row.shape[1]))))
    cv2.imwrite(str(path), np.vstack(rows))
    model.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data/rv_depth")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_val_logs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--unfreeze_last", type=int, default=0)
    ap.add_argument("--rgb_guidance", action="store_true")
    ap.add_argument("--backbone_lr", type=float, default=2e-5)
    args = ap.parse_args()

    run = make_run_dir("geometry", vars(args))
    log = logging.getLogger("train")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data).expanduser()
    logs = sorted(p.name for p in root.iterdir() if (p / "index.jsonl").exists())
    val_logs, train_logs = logs[: args.n_val_logs], logs[args.n_val_logs :]
    tr, va = DepthSamples(root, train_logs, augment=True), DepthSamples(root, val_logs, augment=False)
    log.info(f"train {len(tr)} samples / {len(train_logs)} logs, val {len(va)} / {len(val_logs)} logs, device {dev}")
    tl = DataLoader(tr, batch_sampler=OrientationBatches(tr, args.batch, True), num_workers=args.workers, persistent_workers=True)
    vl = DataLoader(va, batch_sampler=OrientationBatches(va, args.batch, False), num_workers=2)

    model = GeometryNet(unfreeze_last=args.unfreeze_last, rgb_guidance=args.rgb_guidance).to(dev)
    if args.unfreeze_last == 0:
        model.backbone.half()
    params = [p for p in model.parameters() if p.requires_grad]
    bb = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    hd = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    log.info(f"trainable params head {sum(p.numel() for p in hd) / 1e6:.1f} M, backbone {sum(p.numel() for p in bb) / 1e6:.1f} M")
    groups = [{"params": hd, "lr": args.lr}] + ([{"params": bb, "lr": args.backbone_lr}] if bb else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    total = args.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.05)

    _orig_features = model.features

    def features_half(image):  # run the frozen backbone in fp16
        return _orig_features(image.half())

    if args.unfreeze_last == 0:
        model.features = features_half
    step, t0, hist = 0, time.time(), []
    for ep in range(args.epochs):
        for b in tl:
            depth, dyn = model(b["image"].to(dev), b["fx"].to(dev))
            loss, parts = losses(depth, dyn, b["depth"].to(dev), b["label"].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                log.info(f"ep {ep} step {step}/{total} loss {loss.item():.3f} {parts} {(time.time() - t0) / step:.2f}s/step")
        metrics = evaluate(model, vl, dev)
        hist.append({"epoch": ep, **metrics})
        log.info(f"epoch {ep} val {metrics}")
        frozen = len(model.backbone.encoder.layer) - args.unfreeze_last
        keep = lambda k: not k.startswith("backbone.") or any(f"encoder.layer.{i}." in k for i in range(frozen, 99))  # noqa: E731
        torch.save({k: v for k, v in model.state_dict().items() if keep(k)}, run / "head.pt")
        (run / "model_cfg.json").write_text(json.dumps({"unfreeze_last": args.unfreeze_last, "rgb_guidance": args.rgb_guidance}))
        visual(model, va, dev, run / f"val_ep{ep}.jpg")
        (run / "metrics.json").write_text(json.dumps(hist, indent=2))
    log.info(f"done: {run}")


if __name__ == "__main__":
    main()
