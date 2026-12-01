"""Camera-only geometry from MapAnything (W59): one joint multi-view metric solve per update.

All cameras at the current tick plus the same cameras `n_past` updates back go through MapAnything together, with our
calibration and ego poses (OpenCV cam2world, metric). On the Tesla clip its depth is far more consistent over time
than per-view or DA3 depth (13 % vs 23 % frame-to-frame disagreement). Points come straight from its world-frame
`pts3d` (no re-projection through a cropped grid), colours from its own input image, so geometry and colour always
match. Moving things are found by scene change against the map (category-free, see change_detect.py), with steady
cells promoted back to static. Causal: only frames up to now.
"""

from __future__ import annotations

import os
from collections import deque

import numpy as np
import torch

from rv.data.harness import FrameSet
from rv.splat.stream_map import Gaussians

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


class MapAnythingSource:
    name = "camera-only: MapAnything multi-view metric (no LiDAR)"

    def __init__(self, device: torch.device, model: str = "facebook/map-anything-apache", n_past: int = 1,
                 past_every: int = 1, max_range_m: float = 80.0, conf_pct: float = 20.0):
        from mapanything.models import MapAnything

        self.dev, self.n_past, self.past_every, self.max_range, self.conf_pct = device, n_past, past_every, max_range_m, conf_pct
        self.net = MapAnything.from_pretrained(model).to(device).eval()
        self.hist: deque = deque(maxlen=max(1, n_past * past_every))
        self.origin = None
        self.shadow_margin = 0.0
        self.started_moving = []
        self.last_views = None
        self.change_detect, self.map_ref, self._chg_xyz = False, None, None
        self.ego_box = (-1.25, 4.05, 1.2, 2.0)
        self.stride = 2

    def _T(self, fs: FrameSet, c: str) -> np.ndarray:
        T = (fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c]).copy()
        T[:3, 3] -= self.origin
        return T

    @torch.no_grad()
    def update(self, fs: FrameSet):
        from mapanything.utils.image import preprocess_inputs

        from rv.runtime.thermal import ensure_headroom

        dev = self.dev
        cams = list(fs.images)
        if self.origin is None:
            self.origin = fs.T_world_ego_at_tick[:3, 3].copy()
        past = [self.hist[i] for i in range(len(self.hist) - 1, -1, -self.past_every)][: self.n_past]
        group = [fs] + past
        views = []
        for g in group:
            for c in cams:
                views.append({"img": torch.from_numpy(g.images[c]).float(),
                              "intrinsics": torch.tensor(g.K[c], dtype=torch.float32),
                              "camera_poses": torch.tensor(self._T(g, c), dtype=torch.float32),
                              "is_metric_scale": torch.tensor([True])})
        self.hist.append(fs)
        ensure_headroom(20.0)
        pred = self.net.infer(preprocess_inputs(views), memory_efficient_inference=True, use_amp=True,
                              amp_dtype="bf16", apply_mask=True, mask_edges=True)
        o = torch.tensor(self.origin, dtype=torch.float64, device=dev)
        T_ew = torch.tensor(np.linalg.inv(fs.T_world_ego_at_tick), dtype=torch.float64, device=dev)
        pts, cols, rads, dpts, dcols, drads = [], [], [], [], [], []
        Ds, Tcs, Ks = [], [], []
        if self.change_detect and self.map_ref is not None and len(self.map_ref.static):
            from rv.splat.change_detect import map_points_near

            self._chg_xyz = map_points_near(self.map_ref, torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32,
                                                                       device=dev), radius=60.0)
        else:
            self._chg_xyz = None
        for j, c in enumerate(cams):  # the first len(cams) views are the current tick
            p = pred[j]
            d = p["depth_z"][0, ..., 0].float()
            # W59b: its world frame is re-centred on its first view, so place each camera-frame point with OUR exact
            # camera pose instead (calibration + ego pose; the camera frame is the same in the cropped grid)
            Twc = torch.tensor(fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c], dtype=torch.float64, device=dev)
            pc = p["pts3d_cam"][0].double()
            pw = (pc @ Twc[:3, :3].T + Twc[:3, 3]).float()  # H x W x 3 world
            K = p["intrinsics"][0].float()
            img = p["img_no_norm"][0].float()
            img = img / 255.0 if float(img.max()) > 1.5 else img
            msk = p["mask"][0, ..., 0].bool() if "mask" in p else torch.ones_like(d, dtype=torch.bool)
            conf = p["conf"][0].float()
            ok = msk & (d > 0.5) & (d < self.max_range) & (conf >= torch.quantile(conf[msk].flatten(), self.conf_pct / 100)
                                                         if bool(msk.any()) else conf > 0)
            pe = pw.double() @ T_ew[:3, :3].T.float().double() + T_ew[:3, 3]  # ego frame
            b0, b1, hw, hz = self.ego_box
            own = (pe[..., 0] > b0) & (pe[..., 0] < b1) & (pe[..., 1].abs() < hw) & (pe[..., 2] < hz)
            ok &= ~own & (pe[..., 2] < 25.0)
            # W59c: densify at OUR resolution: MapAnything points -> z-buffer in our full camera (stride 2), closed, then
            # every pixel of the real photo becomes a point (dense, real colours) where its depth is supported
            sg = self.stride
            Kf = torch.tensor(fs.K[c], dtype=torch.float32, device=dev).clone()
            Kf[:2] /= sg
            Hf, Wf = fs.images[c].shape[0] // sg, fs.images[c].shape[1] // sg
            Tcw = torch.linalg.inv(Twc)
            from rv.splat.change_detect import map_depth

            Df = map_depth(pw[ok], Tcw, Kf, Hf, Wf, close=1)
            sup = torch.isfinite(Df).float()
            Dn = torch.where(torch.isfinite(Df), 1.0 / Df, torch.zeros_like(Df))
            k = 7
            num = torch.nn.functional.avg_pool2d(Dn[None, None], k, 1, k // 2)[0, 0]
            den = torch.nn.functional.avg_pool2d(sup[None, None], k, 1, k // 2)[0, 0]
            inv = torch.where(torch.isfinite(Df), Dn, num / den.clamp(min=1e-6))  # fill small gaps in inverse depth
            okf = (den > 0.25) & (inv > 1.0 / self.max_range)
            zf = 1.0 / inv.clamp(min=1e-4)
            vv, uu = torch.meshgrid(torch.arange(Hf, device=dev) + 0.5, torch.arange(Wf, device=dev) + 0.5, indexing="ij")
            ray = torch.stack([(uu - Kf[0, 2]) / Kf[0, 0], (vv - Kf[1, 2]) / Kf[1, 1], torch.ones_like(uu)], -1)
            pcf = ray * zf[..., None]
            pwf = (pcf.double() @ Twc[:3, :3].T + Twc[:3, 3]).float()
            pef = pwf.double() @ T_ew[:3, :3].T + T_ew[:3, 3]
            ownf = (pef[..., 0] > b0) & (pef[..., 0] < b1) & (pef[..., 1].abs() < hw) & (pef[..., 2] < hz)
            okf &= ~ownf & (pef[..., 2] < 25.0)
            imgf = torch.from_numpy(np.ascontiguousarray(fs.images[c][::sg, ::sg][:Hf, :Wf])).to(dev).float() / 255
            dynf = torch.zeros_like(okf)
            if self._chg_xyz is not None:
                from rv.splat.change_detect import changed_mask, grow_region

                Dm = map_depth(self._chg_xyz, Tcw.float(), Kf, Hf, Wf)
                Dv = torch.where(okf, zf, torch.zeros_like(zf))
                hgt = pef[..., 2].float()
                body = (hgt > 0.2) & (hgt < 4.5)
                dynf = grow_region(changed_mask(Dv, Dm, rel=0.2, abs_m=1.0) & body, Dv, allow=body) & okf
            rad = zf / Kf[0, 0] * 0.7
            st = okf & ~dynf
            pts.append(pwf[st]); cols.append(imgf[st]); rads.append(rad[st])
            if bool(dynf.any()):
                from rv.splat.oracle import _promote_static_impl

                q = pwf[dynf]
                bx = _promote_static_impl(self, q, torch.full((q.shape[0],), -3, device=dev), count_update=(j == 0))
                steady = bx == -1
                pts.append(q[steady]); cols.append(imgf[dynf][steady]); rads.append(rad[dynf][steady])
                dpts.append(q[~steady]); dcols.append(imgf[dynf][~steady]); drads.append(rad[dynf][~steady])
            d, K = torch.where(okf, zf, torch.zeros_like(zf)), Kf
            Ds.append(d)
            Tcs.append(torch.linalg.inv(Twc).float())
            Ks.append(K)
        GH = max(x.shape[0] for x in Ds)
        GW = max(x.shape[1] for x in Ds)
        D = torch.stack([torch.nn.functional.pad(x, (0, GW - x.shape[1], 0, GH - x.shape[0])) for x in Ds])
        self.last_views = {"D": D, "T_cw": torch.stack(Tcs), "K": torch.stack(Ks)}
        z3 = torch.zeros(0, 3, device=dev)
        static = Gaussians(torch.cat(pts) if pts else z3, torch.cat(cols) if cols else z3,
                           torch.cat(rads) if rads else torch.zeros(0, device=dev))
        dyn_g = Gaussians(torch.cat(dpts) if dpts else z3, torch.cat(dcols) if dcols else z3,
                          torch.cat(drads) if drads else torch.zeros(0, device=dev))
        return static, dyn_g, None, fs.tick_ts_ns / 1e9
