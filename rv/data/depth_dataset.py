"""Training data for the photos-only geometry net [B]: camera image + sparse LiDAR depth + static/dynamic labels.

Offline only (uses LiDAR, GT boxes and both temporal neighbours for velocities). Each sample is one camera
image resized to 518 px on the long side, a uint16 depth PNG in millimetres (0 = no LiDAR return) and a uint8
label PNG (0 = none, 1 = static, 2 = moving object), plus the scaled intrinsics in index.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from rv.data.av2_log import RING_CAMERAS, AV2Log
from rv.geometry.se3 import quat_to_rot, se3_inv, transform_points
from rv.splat.oracle import DEFORMABLE, DYNAMIC_CATEGORIES

LONG_SIDE = 518  # multiple of 14 (DINOv2 patch)
SHORT_SIDE = 392


def _moving_tracks(ann) -> set[str]:
    """Tracks that move > 1 m over the whole log (offline knowledge), plus all deformable ones."""
    out = set()
    for uuid, g in ann.groupby("track_uuid"):
        if g.category.iloc[0] in DEFORMABLE:
            out.add(uuid)
        elif g.category.iloc[0] in DYNAMIC_CATEGORIES and len(g) > 1:
            out.add(uuid)  # refined below in world frame
    return out


def prep_log(log_path: Path, out_dir: Path, every: int = 4) -> int:
    log = AV2Log(log_path, RING_CAMERAS)
    out = out_dir / log.log_id
    out.mkdir(parents=True, exist_ok=True)
    ann = log.annotations
    ann_ts = np.unique(ann.timestamp_ns.values)
    # world-frame box centres per sweep, to decide which tracks really move and to get velocities
    world = {}
    for ts in ann_ts:
        a = ann[ann.timestamp_ns == ts]
        T = log.ego_poses.interp(int(ts))
        c = a[["tx_m", "ty_m", "tz_m"]].values @ T[:3, :3].T + T[:3, 3]
        world[int(ts)] = (a, c, T)
    track_pos: dict[str, list] = {}
    for ts, (a, c, _) in world.items():
        for u, ci in zip(a.track_uuid.values, c):
            track_pos.setdefault(u, []).append((ts, ci))
    moving = set()
    for u, lst in track_pos.items():
        cat = ann[ann.track_uuid == u].category.iloc[0]
        p = np.array([x[1] for x in lst])
        if cat in DEFORMABLE or (cat in DYNAMIC_CATEGORIES and np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max() > 1.0):
            moving.add(u)

    def velocity(u, ts):
        lst = sorted(track_pos[u], key=lambda x: x[0])
        i = [x[0] for x in lst].index(ts)
        j0, j1 = max(i - 1, 0), min(i + 1, len(lst) - 1)
        if j1 == j0:
            return np.zeros(3)
        return (lst[j1][1] - lst[j0][1]) / ((lst[j1][0] - lst[j0][0]) / 1e9)

    n = 0
    with open(out / "index.jsonl", "w") as idx:
        for cam in RING_CAMERAS:
            calib = log.calib[cam]
            portrait = calib.height > calib.width
            W, H = (SHORT_SIDE, LONG_SIDE) if portrait else (LONG_SIDE, SHORT_SIDE)
            K = log.scaled_K(cam, W, H)
            for ts in log.cam_ts[cam][::every]:
                ts = int(ts)
                sweep = int(ann_ts[np.argmin(np.abs(ann_ts - ts))])
                if abs(sweep - ts) > 60e6:
                    continue
                a, c_w, T_we_s = world[sweep]
                pts = log.read_lidar(sweep)[["x", "y", "z"]].values.astype(np.float64)
                p_w = transform_points(T_we_s, pts)
                lab = np.ones(len(pts), np.uint8)
                # points inside moving boxes: advect to the image time and label as dynamic
                R = quat_to_rot(a[["qw", "qx", "qy", "qz"]].values)
                for k, u in enumerate(a.track_uuid.values):
                    if u not in moving:
                        continue
                    local = (pts - a[["tx_m", "ty_m", "tz_m"]].values[k]) @ R[k]
                    half = a[["length_m", "width_m", "height_m"]].values[k] / 2
                    inside = np.all(np.abs(local) < half + np.array([0.15, 0.15, 0.2]), axis=1) & (local[:, 2] > -half[2] + 0.12)
                    if inside.any():
                        p_w[inside] += velocity(u, sweep) * ((ts - sweep) / 1e9)
                        lab[inside] = 2
                T_cw = se3_inv(log.ego_poses.interp(ts) @ calib.T_ego_cam)
                pc = transform_points(T_cw, p_w)
                keep = pc[:, 2] > 0.5
                pc, l = pc[keep], lab[keep]
                uv = pc @ K.T
                u_, v_ = (uv[:, 0] / uv[:, 2]).astype(int), (uv[:, 1] / uv[:, 2]).astype(int)
                ok = (u_ >= 0) & (u_ < W) & (v_ >= 0) & (v_ < H)
                u_, v_, z, l = u_[ok], v_[ok], pc[ok, 2], l[ok]
                order = np.argsort(-z)  # write far first so the nearest point wins per pixel
                depth = np.zeros((H, W), np.uint16)
                label = np.zeros((H, W), np.uint8)
                depth[v_[order], u_[order]] = np.clip(z[order] * 1000, 1, 65535).astype(np.uint16)
                label[v_[order], u_[order]] = l[order]
                img = log.read_image(cam, ts, 2)
                img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                stem = f"{cam}_{ts}"
                cv2.imwrite(str(out / f"{stem}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(out / f"{stem}_d.png"), depth)
                cv2.imwrite(str(out / f"{stem}_l.png"), label)
                idx.write(json.dumps({"stem": stem, "cam": cam, "ts": ts, "K": K.tolist(), "w": W, "h": H}) + "\n")
                n += 1
    return n


class DepthSamples(Dataset):
    def __init__(self, root: str | Path, logs: list[str], augment: bool = True):
        self.items = []
        root = Path(root).expanduser()
        for log in logs:
            for line in open(root / log / "index.jsonl"):
                d = json.loads(line)
                d["dir"] = str(root / log)
                self.items.append(d)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        d = self.items[i]
        base = Path(d["dir"]) / d["stem"]
        img = cv2.cvtColor(cv2.imread(f"{base}.jpg"), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(f"{base}_d.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        label = cv2.imread(f"{base}_l.png", cv2.IMREAD_UNCHANGED)
        K = np.array(d["K"], np.float32)
        # sky (bright blue/white, upper half, no LiDAR return) -> supervise as far away (80 m)
        hsv_b = img.mean(-1)
        sky = (depth == 0) & (hsv_b > 140) & ((img[..., 2].astype(int) > img[..., 0].astype(int) + 10) | (hsv_b > 200))
        sky[img.shape[0] // 2 :] = False
        depth = np.where(sky, 80.0, depth).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:  # horizontal flip
                img, depth, label = img[:, ::-1], depth[:, ::-1], label[:, ::-1]
                K[0, 2] = img.shape[1] - K[0, 2]
            img = img.astype(np.float32) * np.random.uniform(0.7, 1.3) + np.random.uniform(-20, 20)
            img = np.clip(img, 0, 255)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0,
            "depth": torch.from_numpy(np.ascontiguousarray(depth)),
            "label": torch.from_numpy(np.ascontiguousarray(label)).long(),
            "fx": torch.tensor(K[0, 0]),
            "portrait": torch.tensor(img.shape[0] > img.shape[1]),
        }
