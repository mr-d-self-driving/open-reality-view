#!/usr/bin/env python
"""Self-supervised training pairs for the generator ("painter"): render of the photos-only reconstruction
from a HELD-OUT camera's pose (that camera never feeds the map) -> the real image that camera recorded.

Streams AV2 logs (every 2nd camera frame, no LiDAR needed), runs the live pipeline offline per held-out
camera, saves (render rgb, alpha, depth, previous target) -> target at 512x384, deletes the raw log.

  python scripts/prep_painter_dataset.py --ckpt runs/<date>_geometry/head.pt --n_logs 12
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.runtime.device import pick_device  # noqa: E402
from rv.data.av2_log import RING_CAMERAS, AV2Log  # noqa: E402
from rv.data.harness import ReplayHarness  # noqa: E402
from rv.geometry.se3 import se3_inv  # noqa: E402
from rv.splat.learned_source import LearnedGeometrySource  # noqa: E402
from rv.splat.raster_metal import render  # noqa: E402
from rv.compose.background import background  # noqa: E402
from rv.compose.projective_texture import TextureViews, fill_sky, retexture  # noqa: E402
from rv.splat.stream_map import StreamingGaussianMap  # noqa: E402
from scripts.prep_depth_dataset import BUCKET, s5  # noqa: E402

W, H = 512, 384
HELD_OUT = ["ring_front_left", "ring_front_right", "ring_rear_left", "ring_rear_right"]  # overlap their neighbours


def fetch(split: str, log_id: str, dest: Path, every: int, with_lidar: bool = False) -> None:
    files = [line.split()[-1] for line in s5("ls", f"{BUCKET}/{split}/{log_id}/*").splitlines() if line.strip()]
    keep, cams = [], {c: [] for c in RING_CAMERAS}
    for f in files:
        p = f.split("/")
        if p[0] == "sensors" and p[1] == "cameras" and p[2] in cams:
            cams[p[2]].append(f)
        elif p[0] == "calibration" or f.endswith("city_SE3_egovehicle.feather"):
            keep.append(f)
        elif with_lidar and (p[0] == "sensors" and p[1] == "lidar" or f == "annotations.feather"):
            keep.append(f)
    for lst in cams.values():
        keep += sorted(lst)[::every]
    (dest / log_id / "sensors" / "lidar").mkdir(parents=True, exist_ok=True)
    cmds = dest / "cmds.txt"
    cmds.write_text("".join(f"cp {BUCKET}/{split}/{log_id}/{f} {dest / log_id / f}\n" for f in keep))
    s5("run", str(cmds))


CTX_W, CTX_H = 256, 192


def run_pass(log_path: Path, held: str, make_source, dev, out: Path, idx, every_tick: int = 2,
             save_context: bool = False) -> int:
    cams = tuple(c for c in RING_CAMERAS if c != held)
    h = ReplayHarness(log_path, realtime=False, cameras=cams, decode_scale=1, max_skew_ms=120.0)
    source = make_source(h)
    raw = AV2Log(log_path, (held,))
    gmap = StreamingGaussianMap(dev, voxel_m=0.07, max_static=4_000_000)
    calib = raw.calib[held]
    K = calib.K.copy()
    K[0] *= W / calib.width
    K[1] *= H / calib.height
    K_t = torch.tensor(K, dtype=torch.float32, device=dev)
    prev_target, n = None, 0
    for fs in h:
        upd = source.update(fs)
        if upd is None:
            continue
        static, dyn, boxes, t_ref = upd
        if boxes is None:  # photos-only geometry
            gmap.carve_near(dyn.xyz)
            gmap.insert_static(static, t_ref)
            gmap.set_transient(dyn)
        else:  # LiDAR stand-in geometry with tracked objects
            if len(boxes):
                gmap.carve(lambda xyz: boxes.label(xyz, t_ref) >= 0)
            gmap.insert_static(static, t_ref)
            gmap.update_objects(boxes, dyn, t_ref)
        gmap.cull(torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev), t_ref)
        ts_arr = raw.cam_ts[held]
        j = int(np.searchsorted(ts_arr, fs.tick_ts_ns, side="right")) - 1
        if j < 0 or fs.tick_idx < 10 or fs.tick_idx % every_tick:  # let the map warm up first
            continue
        ts = int(ts_arr[j])
        T_cw = se3_inv(raw.ego_poses.interp(ts) @ calib.T_ego_cam)
        g, _, _ = gmap.snapshot().gather(t_ref)
        o = render(g.xyz, g.rgb, g.radius, K_t, torch.tensor(T_cw, dtype=torch.float32, device=dev), W, H,
                   max_radius_px=7, fill_holes=1, near=0.5)
        # same appearance pipeline as the live system: photo texture from the OTHER cameras + real sky
        T_wc_h = torch.tensor(np.linalg.inv(T_cw), dtype=torch.float32, device=dev)
        views = TextureViews.from_map(fs, g, dev)
        rgb_t, real_sky = retexture(o.rgb, o.depth, o.alpha, K_t, T_wc_h, views, float(fs.T_world_ego_at_tick[2, 3]))
        bg0 = background(K_t, np.linalg.inv(T_cw), float(fs.T_world_ego_at_tick[2, 3]), H, W)
        sky_dir = (bg0[..., 2] > bg0[..., 0] + 0.05) & (o.alpha < 0.3)
        rgb_t, real_sky = fill_sky(rgb_t, real_sky, sky_dir, bg0)
        a_t = o.alpha  # inpainted sky is a hint only: the painter may replace it (e.g. bright building tops)
        o = type(o)(rgb_t, a_t, o.depth, o.n_visible, o.n_fragments)
        target = cv2.resize(raw.read_image(held, ts, 2), (W, H), interpolation=cv2.INTER_AREA)
        stem = f"{log_path.name[:8]}_{held}_{ts}"
        rgb = (o.rgb.cpu().numpy() * 255).astype(np.uint8)
        a = (o.alpha.cpu().numpy() * 255).astype(np.uint8)
        d = o.depth.cpu().numpy()
        d = np.where(np.isinf(d), 0, np.clip(d * 256, 0, 65535)).astype(np.uint16)  # 1/256 m units
        cv2.imwrite(str(out / f"{stem}_r.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / f"{stem}_a.png"), a)
        cv2.imwrite(str(out / f"{stem}_d.png"), d)
        cv2.imwrite(str(out / f"{stem}_t.jpg"), cv2.cvtColor(target, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if save_context:  # AVM-style context: the other cameras' frames + intrinsics + poses relative to the target
            Kc, Tc = [], []
            for j, c in enumerate(fs.images):
                im = cv2.resize(fs.images[c], (CTX_W, CTX_H), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / f"{stem}_c{j}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                k = fs.K[c].copy()
                k[0] *= CTX_W / fs.images[c].shape[1]
                k[1] *= CTX_H / fs.images[c].shape[0]
                Kc.append(k)
                Tc.append(T_cw @ fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c])  # context cam -> target cam
            np.savez(out / f"{stem}_ctx.npz", K=np.array(Kc, np.float32), T=np.array(Tc, np.float32),
                     K_t=K.astype(np.float32))
        idx.write(json.dumps({"stem": stem, "prev": prev_target, "held": held, "ts": ts}) + "\n")
        prev_target = stem
        n += 1
    h.close()
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", choices=["learned", "oracle"], default="learned")
    ap.add_argument("--ckpt", help="geometry net checkpoint (learned geometry)")
    ap.add_argument("--n_logs", type=int, default=12)
    ap.add_argument("--held_per_log", type=int, default=2)
    ap.add_argument("--out", default="~/data/rv_painter")
    ap.add_argument("--skip_first", type=int, default=40, help="skip the logs used to train the geometry net")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--save_context", action="store_true", help="also save context frames for the AVM-style painter")
    args = ap.parse_args()
    dev = pick_device()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logs = sorted(line.split()[-1].rstrip("/") for line in s5("ls", f"{BUCKET}/train/").splitlines() if "DIR" in line)
    random.Random(0).shuffle(logs)  # same order as prep_depth_dataset -> skip its logs
    logs = logs[args.skip_first : args.skip_first + args.n_logs]
    if args.geometry == "learned":
        learned = LearnedGeometrySource(dev, args.ckpt)
        make_source = lambda h: learned  # noqa: E731
    else:
        from rv.splat.oracle import LidarOracleSource

        make_source = lambda h: LidarOracleSource(h, dev, stride=args.stride)  # noqa: E731
    with open(out / "index.jsonl", "a") as idx:
        for i, log_id in enumerate(logs):
            t0 = time.time()
            tmp = Path(tempfile.mkdtemp(prefix="av2p_", dir=out.parent))
            try:
                fetch("train", log_id, tmp, every=2, with_lidar=args.geometry == "oracle")
                held = random.Random(i).sample(HELD_OUT, args.held_per_log)
                n = sum(run_pass(tmp / log_id, c, make_source, dev, out, idx, save_context=args.save_context) for c in held)
                idx.flush()
                print(f"[{i + 1}/{len(logs)}] {log_id}: {n} pairs ({held}) in {time.time() - t0:.0f}s", flush=True)
            except Exception as e:
                print(f"[{i + 1}/{len(logs)}] {log_id}: FAILED {e!r}", flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
