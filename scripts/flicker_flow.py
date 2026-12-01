#!/usr/bin/env python
"""Motion-compensated flicker (W67): neighbours f(t-1), f(t+1) are warped onto f(t) with optical flow (DIS); what is
left is appearance that changes on surfaces that moved consistently = flicker. Calibrated against the real input
camera tiles in the same video (true video, no flicker).

  python scripts/flicker_flow.py runs/<run>/demo.mp4 --out runs/<run>/flicker
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np

REGIONS = {"chase": (0, 0, 1440, 810), "cam_side_left": (0, 810, 360, 1080), "cam_rear_right": (720, 810, 1080, 1080)}


def warp(img, flow):
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video); fr = []
    while True:
        ok, f = cap.read()
        if not ok or (a.max and len(fr) >= a.max): break
        fr.append(f)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    res = {k: [] for k in REGIONS}; heat = None; maps = []
    for t in range(1, len(fr) - 1):
        for k, (x0, y0, x1, y1) in REGIONS.items():
            g = [cv2.resize(cv2.cvtColor(fr[t + d][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), None, fx=a.scale, fy=a.scale,
                            interpolation=cv2.INTER_AREA) for d in (-1, 0, 1)]
            fa = dis.calc(g[1], g[0], None); fb = dis.calc(g[1], g[2], None)
            wa, wb = warp(g[0], fa).astype(np.float32), warp(g[2], fb).astype(np.float32)
            c = g[1].astype(np.float32)
            # flicker: both neighbours agree with each other but disagree with t (pop on one frame), or t-1 -> t changes
            r = np.minimum(np.abs(c - wa), np.abs(c - wb))
            r = cv2.GaussianBlur(r, (0, 0), 1.5)
            res[k].append(float(r.mean()))
            if k == "chase":
                heat = r if heat is None else heat + r
                maps.append(r.astype(np.float16))
    lines = []
    for k, v in res.items():
        v = np.array(v); lines.append(f"{k:16s} mean {v.mean():.2f}  p95 {np.percentile(v, 95):.2f}")
    heat /= max(1, len(maps))
    x0, y0, x1, y1 = REGIONS["chase"]
    base = cv2.resize(fr[len(fr) // 2][y0:y1, x0:x1], None, fx=a.scale, fy=a.scale)
    hm = cv2.applyColorMap(np.clip(heat * 255 / 8, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(out / "flow_heat.jpg"), np.hstack([base, hm]))
    np.save(out / "flow_maps.npy", np.stack(maps))
    (out / "flow_flicker.txt").write_text("\n".join(lines) + "\n" + "\n".join(f"f{i+1} {x:.2f}" for i, x in enumerate(res["chase"])) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
