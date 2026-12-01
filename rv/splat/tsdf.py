"""Rolling TSDF fusion for camera-only depth (W42): one consistent surface from all cameras and all updates.

Camera-only depth (DA3 etc.) shifts a little every update; inserting each update's points stacks the shifts into
layers, steps and gaps ("patchwork road", doubled walls). Here every depth map is integrated into a truncated signed
distance field (KinectFusion-style weighted running average) on a dense grid that rolls with the car. The fused
surface is then ray-cast back into each camera, and the back-projection uses that fused depth (colours stay at full
camera resolution). Noise averages out over cameras and time instead of being drawn.

Causal: only depth maps up to now are integrated. Memory: 800 x 800 x 64 cells at 0.15 m ~ 41 M cells
(tsdf fp16 + weight fp16 = 164 MB).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class RollingTSDF:
    def __init__(self, device: torch.device, voxel: float = 0.15, half_xy: float = 60.0, z_min: float = -3.0,
                 z_max: float = 6.6, trunc_min: float = 0.3, trunc_rel: float = 0.04, max_w: float = 30.0,
                 recenter_m: float = 15.0, min_w: float = 0.5):
        self.dev, self.v = device, voxel
        self.nx = self.ny = int(round(2 * half_xy / voxel))
        self.nz = int(round((z_max - z_min) / voxel))
        self.half, self.z_min = half_xy, z_min
        self.trunc_min, self.trunc_rel, self.max_w, self.recenter = trunc_min, trunc_rel, max_w, recenter_m
        self.min_w = min_w
        self.tsdf = torch.ones(self.nx, self.ny, self.nz, dtype=torch.float16, device=device)
        self.w = torch.zeros(self.nx, self.ny, self.nz, dtype=torch.float16, device=device)
        self.origin = None  # world xyz (float64) of cell (0, 0, 0) corner; z relative to the ground at start
        self._grid = None

    # ---- grid placement -------------------------------------------------------------------------------------------
    def _place(self, ego_xyz) -> None:
        import numpy as np

        e = np.asarray(ego_xyz, dtype=np.float64)
        want = np.array([e[0] - self.half, e[1] - self.half, e[2] + self.z_min])
        want = np.round(want / self.v) * self.v
        if self.origin is None:
            self.origin = want
            return
        shift = np.round((want - self.origin) / self.v).astype(int)
        shift[2] = 0  # keep the vertical placement (roads are mostly flat over a clip)
        if np.abs(shift[:2] * self.v).max() < self.recenter:
            return
        sx, sy = int(shift[0]), int(shift[1])
        for name in ("tsdf", "w"):
            a = getattr(self, name)
            b = torch.ones_like(a) if name == "tsdf" else torch.zeros_like(a)
            xs, xd = (slice(sx, None), slice(0, self.nx - sx)) if sx >= 0 else (slice(0, self.nx + sx), slice(-sx, None))
            ys, yd = (slice(sy, None), slice(0, self.ny - sy)) if sy >= 0 else (slice(0, self.ny + sy), slice(-sy, None))
            if abs(sx) < self.nx and abs(sy) < self.ny:
                b[xd, yd] = a[xs, ys]
            setattr(self, name, b)
        self.origin = self.origin + np.array([sx, sy, 0]) * self.v
        self._grid = None

    def _centres(self) -> torch.Tensor:
        """Cell centres relative to the grid origin (float32, metres): nx*ny*nz x 3 (cached)."""
        if self._grid is None:
            ix = (torch.arange(self.nx, device=self.dev) + 0.5) * self.v
            iy = (torch.arange(self.ny, device=self.dev) + 0.5) * self.v
            iz = (torch.arange(self.nz, device=self.dev) + 0.5) * self.v
            self._grid = (ix, iy, iz)
        return self._grid

    # ---- integration ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def integrate(self, depths: list[torch.Tensor], Ks: list[torch.Tensor], T_wcs: list[torch.Tensor], ego_xyz,
                  valid: list[torch.Tensor]) -> None:
        """depths: per camera H x W metric depth (camera z); Ks: 3x3 for that grid; T_wcs: 4x4 float64 camera->world;
        valid: H x W bool (no sky / movers / own car)."""
        self._place(ego_xyz)
        ix, iy, iz = self._centres()
        o = torch.tensor(self.origin, dtype=torch.float64, device=self.dev)
        sdf_acc = torch.zeros(self.nx, self.ny, self.nz, device=self.dev)
        w_acc = torch.zeros(self.nx, self.ny, self.nz, device=self.dev)
        for D, K, T, ok in zip(depths, Ks, T_wcs, valid):
            H, W = D.shape
            T_cw = torch.linalg.inv(T)
            R = T_cw[:3, :3].float()
            t = (T_cw[:3, :3] @ o + T_cw[:3, 3]).float()  # grid origin in camera coordinates
            Dm = torch.where(ok & (D > 0.3), D, torch.zeros_like(D))
            for x0 in range(0, self.nx, 100):  # slabs keep the temporaries small
                xs = ix[x0:x0 + 100]
                P = (xs[:, None, None, None] * R[:, 0] + iy[None, :, None, None] * R[:, 1]
                     + iz[None, None, :, None] * R[:, 2] + t)
                z = P[..., 2]
                u = K[0, 0] * P[..., 0] / z.clamp(min=1e-3) + K[0, 2]
                vv = K[1, 1] * P[..., 1] / z.clamp(min=1e-3) + K[1, 2]
                inb = (z > 0.5) & (u >= 0) & (vv >= 0) & (u < W - 1) & (vv < H - 1)
                ui = u.clamp(0, W - 1).long()
                vi = vv.clamp(0, H - 1).long()
                d = Dm[vi, ui]
                good = inb & (d > 0)
                tr = (self.trunc_rel * d).clamp(min=self.trunc_min)
                sdf = (d - z) / tr
                near = good & (sdf > -1.0)  # behind the surface by more than the truncation: unknown, untouched
                wgt = near.float() / (1.0 + 0.02 * d * d) ** 0.5  # far depth is less certain
                sdf_acc[x0:x0 + 100] += torch.where(near, sdf.clamp(max=1.0) * wgt, torch.zeros_like(sdf))
                w_acc[x0:x0 + 100] += wgt
        upd = w_acc > 0
        w_old = self.w.float()
        new_w = (w_old + w_acc).clamp(max=self.max_w)
        fused = (self.tsdf.float() * w_old + sdf_acc) / (w_old + w_acc).clamp(min=1e-6)
        self.tsdf = torch.where(upd, fused, self.tsdf.float()).half()
        self.w = torch.where(upd, new_w, w_old).half()

    # ---- ray casting -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def raycast(self, K: torch.Tensor, T_wc: torch.Tensor, H: int, W: int, d_init: torch.Tensor,
                window: float = 0.35, steps: int = 40, min_w: float | None = None) -> torch.Tensor:
        """Fused depth per pixel (0 = no fused surface near the initial depth). Searches [d(1-window), d(1+window)]
        around the per-frame depth for the TSDF zero crossing (+ -> -)."""
        if self.origin is None:
            return torch.zeros(H, W, device=self.dev)
        min_w = self.min_w if min_w is None else min_w
        o = torch.tensor(self.origin, dtype=torch.float64, device=self.dev)
        vv, uu = torch.meshgrid(torch.arange(H, device=self.dev) + 0.5, torch.arange(W, device=self.dev) + 0.5, indexing="ij")
        ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
        Rw = T_wc[:3, :3].float()
        cam = (T_wc[:3, 3] - o).float()  # camera centre in grid coordinates (metres)
        rw = ray @ Rw.T
        has = d_init > 0.3
        d0 = torch.where(has, d_init, torch.ones_like(d_init))
        ts = torch.linspace(1 - window, 1 + window, steps, device=self.dev)
        vol = torch.stack([self.tsdf.float(), self.w.float()])[None]  # 1 x 2 x nx x ny x nz
        size = torch.tensor([self.nx, self.ny, self.nz], device=self.dev, dtype=torch.float32) * self.v
        prev_s, prev_d = None, None
        out = torch.zeros(H, W, device=self.dev)
        found = torch.zeros(H, W, dtype=torch.bool, device=self.dev)
        for k in range(steps):
            d = d0 * ts[k]
            p = cam + rw * d[..., None]
            g = (p / size) * 2 - 1  # grid_sample order: (z, y, x) for a D x H x W = nx x ny x nz volume
            smp = F.grid_sample(vol, g[..., [2, 1, 0]][None, None], mode="bilinear", align_corners=False,
                                padding_mode="zeros")[0, :, 0]  # C x H x W
            s, w = smp[0], smp[1]
            ok = w >= min_w
            if prev_s is not None:
                cross = ok & prev_ok & (prev_s > 0) & (s <= 0) & ~found & has
                a = prev_s / (prev_s - s).clamp(min=1e-6)
                out = torch.where(cross, prev_d + a * (d - prev_d), out)
                found |= cross
            prev_s, prev_d, prev_ok = s, d, ok
        return out
