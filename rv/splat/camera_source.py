"""Camera-only geometry source (Tesla footage: no LiDAR, no boxes).

Dense pixel-level depth = AI depth model (relative) made metric with a flat-road prior: for road pixels,
the known camera height + orientation fix the depth where the ray meets the ground plane; these act as
pseudo-LiDAR for the same robust fusion used with real LiDAR (rv.encoder.mono_fusion). Each pixel group
becomes a Gaussian coloured by the camera. No static/dynamic labels yet: moving objects are cleaned up by
free-space carving in the map.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from rv.data.harness import FrameSet
from rv.encoder.mono_fusion import MonoDepthFusion
from rv.encoder.motion_stereo import plane_sweep
from rv.splat.stream_map import Gaussians


class CameraOnlySource:
    name = "camera-only: AI depth + flat-road metric scale (no LiDAR)"

    def __init__(self, device: torch.device, fusion: MonoDepthFusion, stride: int = 2, max_range_m: float = 80.0,
                 road_rows: float = 0.25):
        self.dev = device
        self.fusion = fusion
        self.stride = stride
        self.max_range = max_range_m
        self.road_rows = road_rows  # bottom fraction of below-horizon pixels used as road samples
        self.shadow_margin = 0.0
        self.last_views = None
        self.started_moving = []
        self._prev: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # cam -> (image, T_wc) of the previous update
        self.use_stereo = False  # tested 23 Nov: short baselines + wet road made it noisier (docs/tesla.md)

    def update(self, fs: FrameSet):
        dev, s = self.dev, self.stride
        pts, cols, rads, views_D, views_T, views_K = [], [], [], [], [], []
        ego_z = float(fs.T_world_ego_at_tick[2, 3])
        for cam, img in fs.images.items():
            H, W = img.shape[0] // s, img.shape[1] // s
            K = fs.K[cam].copy()
            K[:2] /= s
            x = torch.from_numpy(np.ascontiguousarray(img[::s, ::s][:H, :W])).to(dev).permute(2, 0, 1)[None].float() / 255
            disp = self.fusion.relative_disparity(x)[0]
            T_wc = torch.tensor(fs.T_world_ego_at_image[cam] @ fs.T_ego_cam[cam], dtype=torch.float32, device=dev)
            vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
            ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
            rw = ray @ T_wc[:3, :3].T  # world direction per unit camera depth
            cam_h = float(T_wc[2, 3]) - ego_z
            # pseudo-LiDAR from the flat road: depth where each low ray meets the ground plane
            d_ground = cam_h / (-rw[..., 2]).clamp(min=1e-3)
            below = (rw[..., 2] < -0.02) & (d_ground < 40.0)
            rows = torch.arange(H, device=dev)[:, None].expand(H, W)
            road = below & (rows > H * (1 - self.road_rows)) & (x[0].mean(0) > 0.04)  # skip black undistort borders
            pseudo = torch.where(road, d_ground, torch.zeros_like(d_ground))
            depth = self.fusion.fuse(disp[None], pseudo[None])[0]
            if self.use_stereo and cam in self._prev:  # motion stereo: geometric depth from the car's own motion
                x_prev, T_prev = self._prev[cam]
                base = torch.linalg.norm(T_wc[:3, 3] - T_prev[:3, 3])
                if float(base) > 0.3:
                    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
                    st, conf = plane_sweep(x, x_prev, Kt, torch.linalg.inv(T_prev) @ T_wc, depth)
                    good = (conf > 0.5) & (depth > 0)
                    if int(good.sum()) > 500:  # metric scale correction of the AI depth from stereo
                        depth = depth * torch.median(st[good] / depth[good])
                        st, conf = plane_sweep(x, x_prev, Kt, torch.linalg.inv(T_prev) @ T_wc, depth)
                    w = conf.clamp(0, 1)
                    depth = 1 / (w / st.clamp(min=0.3) + (1 - w) / depth.clamp(min=0.3))
            self._prev[cam] = (x, T_wc)
            rgb = x[0].permute(1, 2, 0)
            br, sat = rgb.mean(-1), rgb.max(-1).values - rgb.min(-1).values
            # sky: above the horizon and either sky-coloured or assigned near-zero disparity by the depth model
            sky = (rw[..., 2] > 0.0) & (((br > 0.45) & ((rgb[..., 2] > rgb[..., 0] + 0.02) | (sat < 0.12))) | (disp < disp.quantile(0.05)))
            valid = (depth > 0.5) & (depth < self.max_range) & (x[0].mean(0) > 0.04) & ~sky
            dmax = F.max_pool2d(depth[None, None], 3, 1, 1)[0, 0]
            dmin = -F.max_pool2d(-depth[None, None], 3, 1, 1)[0, 0]
            valid &= dmax <= dmin * 1.08  # drop depth-edge pixels
            ii, jj = torch.nonzero(valid, as_tuple=True)
            z = depth[ii, jj]
            pc = ray[ii, jj] * z[:, None]
            pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
            keep = pw[:, 2] - ego_z < 25.0
            pts.append(pw[keep])
            cols.append(x[0].permute(1, 2, 0)[ii, jj][keep])
            rads.append((z / K[0, 0] * 0.7)[keep])  # pixel footprint at the stride grid
            views_D.append(torch.where(valid, depth, torch.zeros_like(depth)))
            views_T.append(torch.linalg.inv(T_wc))
            views_K.append(torch.tensor(K, dtype=torch.float32, device=dev))
        GH = max(d.shape[0] for d in views_D)
        GW = max(d.shape[1] for d in views_D)
        D = torch.stack([F.pad(d, (0, GW - d.shape[1], 0, GH - d.shape[0])) for d in views_D])
        self.last_views = {"D": D, "T_cw": torch.stack(views_T), "K": torch.stack(views_K)}
        static = Gaussians(torch.cat(pts), torch.cat(cols), torch.cat(rads))
        empty = torch.zeros(0, 3, device=dev)
        return static, Gaussians(empty, empty.clone(), torch.zeros(0, device=dev)), None, fs.tick_ts_ns / 1e9
