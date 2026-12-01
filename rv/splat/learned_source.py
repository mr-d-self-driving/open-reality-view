"""Photos-only geometry source: our trained GeometryNet turns each camera frame into per-pixel Gaussians.

No LiDAR, no boxes: depth and the moving-object mask come from the network. Moving pixels become a
transient layer (replaced every update); static pixels go into the accumulated map.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from rv.data.depth_dataset import LONG_SIDE, SHORT_SIDE
from rv.data.harness import FrameSet
from rv.encoder.geometry_net import GeometryNet
from rv.splat.stream_map import Gaussians

_POOL = ThreadPoolExecutor(max_workers=8)


# AV2 ego car (Ford Fusion Hybrid) side profile, metres above the ground, rear -> front. The roof is capped:
# the cameras sit on a rack that overhangs it, so it never appears in the images.
_BODY_TOP = np.array([[-1.15, 0.50], [-1.15, 0.92], [-0.95, 1.00], [-0.45, 1.05], [0.20, 1.25], [2.45, 1.10],
                      [2.70, 1.00], [3.60, 0.85], [3.85, 0.60]])
_BODY_HALF_W = 0.95


def ego_body_hit(d: np.ndarray, o: np.ndarray, ground_z: float = -0.30, pad: float = 0.10) -> np.ndarray:
    """Rays (unit directions d N x 3 from o, ego frame) that hit the car's own body (hood, trunk, fenders).

    Catches the glossy trunk/fender edges the ground-footprint test misses: rays that graze the body and
    meet the ground far outside the footprint (those pixels mirror the sky and were pasted onto the road
    behind the car as blue blobs). ground_z: ground height in the ego frame (AV2: origin at the rear axle
    centre, ~0.3 m above the ground)."""
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    hit = np.zeros(len(d), bool)
    x0, x1 = _BODY_TOP[0, 0], _BODY_TOP[-1, 0]
    for s in np.arange(0.3, 6.0, 0.02):
        p = o + s * d
        zg = p[:, 2] - ground_z
        top = np.interp(p[:, 0], _BODY_TOP[:, 0], _BODY_TOP[:, 1], left=-1, right=-1) + 0.04
        hw = np.where(zg < 0.95, _BODY_HALF_W, _BODY_HALF_W - (zg - 0.95) / 0.52 * 0.40)  # tumblehome
        hw = hw * (0.55 + 0.45 * np.sqrt(np.clip(np.minimum(p[:, 0] - x0, x1 - p[:, 0]) / 0.9, 0, 1)))  # round ends
        hit |= (zg < top) & (zg > 0.15) & (np.abs(p[:, 1]) < hw + pad) & (p[:, 0] > x0 - pad) & (p[:, 0] < x1 + pad)
    return hit


def ego_mask_grid(K: np.ndarray, T_ego_cam: np.ndarray, h: int, w: int, body: bool = False) -> np.ndarray:
    """Pixels looking at our own car: rays that would meet the ground inside the (padded) ego footprint;
    with body=True also rays that hit the body itself (trunk/fender edges, see ego_body_hit). body=True is
    for texture sources only: geometry sources drop masked cells, and there it hollowed out a nearby car."""
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(jj + 0.5 - K[0, 2]) / K[0, 0], (ii + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(jj, float)], -1)
    d = rays.reshape(-1, 3) @ T_ego_cam[:3, :3].T
    o = T_ego_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / d[:, 2]
    g = o[None, :2] + t[:, None] * d[:, :2]
    foot = (d[:, 2] < 0) & (g[:, 0] > -3.6) & (g[:, 0] < 5.5) & (np.abs(g[:, 1]) < 2.0)
    return (foot | ego_body_hit(d, o) if body else foot).reshape(h, w)


class LearnedGeometrySource:
    name = "photos-only geometry net [B] v1 (no LiDAR)"

    def __init__(self, device: torch.device, ckpt: str | Path, max_range_m: float = 80.0, edge_ratio: float = 1.10,
                 dyn_thresh: float = 0.5):
        self.dev = device
        cfg_path = Path(ckpt).expanduser().parent / "model_cfg.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.net = GeometryNet(**cfg).to(device)
        missing = self.net.load_state_dict(torch.load(Path(ckpt).expanduser(), map_location=device), strict=False)
        assert not [k for k in missing.missing_keys if not k.startswith("backbone.")], missing
        self.net.backbone.half()
        self.net.eval()
        self.max_range = max_range_m
        self.edge_ratio = edge_ratio
        self.dyn_thresh = dyn_thresh
        self._ego: dict[tuple, torch.Tensor] = {}

    @torch.inference_mode()
    def predict(self, images: list[np.ndarray], Ks: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same-shape images (already at net resolution) -> depth B x H x W, moving prob, rgb B x H x W x 3."""
        x = torch.from_numpy(np.stack(images)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        fx = torch.tensor([K[0, 0] for K in Ks], device=self.dev, dtype=torch.float32)
        depth, logit = self.net.head_forward(self.net.features(x.half()), x, fx)
        return depth, torch.sigmoid(logit), x.permute(0, 2, 3, 1)

    def update(self, fs: FrameSet):
        cams = list(fs.images)
        sizes = {c: ((SHORT_SIDE, LONG_SIDE) if fs.images[c].shape[0] > fs.images[c].shape[1] else (LONG_SIDE, SHORT_SIDE)) for c in cams}
        small = dict(zip(cams, _POOL.map(lambda c: cv2.resize(fs.images[c], sizes[c], interpolation=cv2.INTER_AREA), cams)))
        st_parts, dy_parts = [], []
        for portrait in (False, True):
            group = [c for c in cams if (sizes[c][1] > sizes[c][0]) == portrait]
            if not group:
                continue
            w, h = sizes[group[0]]
            Ks = []
            for c in group:
                K = fs.K[c].copy()
                K[0] *= w / fs.images[c].shape[1]
                K[1] *= h / fs.images[c].shape[0]
                Ks.append(K)
            depth, pdyn, rgb = self.predict([small[c] for c in group], Ks)
            for i, c in enumerate(group):
                st, dy = self._to_gaussians(fs, c, Ks[i], depth[i], pdyn[i], rgb[i])
                st_parts.append(st)
                dy_parts.append(dy)
        cat = lambda gs, f: torch.cat([getattr(g, f) for g in gs])  # noqa: E731
        static = Gaussians(cat(st_parts, "xyz"), cat(st_parts, "rgb"), cat(st_parts, "radius"))
        dynamic = Gaussians(cat(dy_parts, "xyz"), cat(dy_parts, "rgb"), cat(dy_parts, "radius"))
        return static, dynamic, None, fs.tick_ts_ns / 1e9

    def _to_gaussians(self, fs: FrameSet, cam: str, K: np.ndarray, D: torch.Tensor, P: torch.Tensor, rgb: torch.Tensor):
        dev = self.dev
        H, W = D.shape
        key = (cam, H, W)
        if key not in self._ego:
            self._ego[key] = torch.from_numpy(ego_mask_grid(K, fs.T_ego_cam[cam], H, W)).to(dev)
        T_wc = torch.tensor(fs.T_world_ego_at_image[cam] @ fs.T_ego_cam[cam], dtype=torch.float32, device=dev)
        bright = rgb.mean(-1)
        sat = rgb.max(-1).values - rgb.min(-1).values
        sky = (bright > 0.5) & ((rgb[..., 2] > rgb[..., 0] + 0.04) | ((sat < 0.1) & (bright > 0.72)))
        # drop pixels straddling depth edges (the net blends foreground/background there -> flying pixels)
        D4 = D[None, None]
        dmax = F.max_pool2d(D4, 3, 1, 1)[0, 0]
        dmin = -F.max_pool2d(-D4, 3, 1, 1)[0, 0]
        valid = (D < self.max_range) & ~sky & ~self._ego[key] & (dmax <= dmin * self.edge_ratio)
        ii, jj = torch.nonzero(valid, as_tuple=True)
        z = D[ii, jj]
        x = (jj.float() + 0.5 - float(K[0, 2])) / float(K[0, 0]) * z
        y = (ii.float() + 0.5 - float(K[1, 2])) / float(K[1, 1]) * z
        pw = torch.stack([x, y, z], 1) @ T_wc[:3, :3].T + T_wc[:3, 3]
        col = rgb[ii, jj]
        radius = z / float(K[0, 0]) * 0.7
        ego_z = float(fs.T_world_ego_at_tick[2, 3])
        keep = pw[:, 2] - ego_z < 30.0
        moving = (P[ii, jj] > self.dyn_thresh) & keep
        st = keep & ~moving
        return Gaussians(pw[st], col[st], radius[st]), Gaussians(pw[moving], col[moving], radius[moving])
