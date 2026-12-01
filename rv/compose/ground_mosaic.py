"""Ground mosaic (W43): a seamless top-down road texture around the car, like a surround-view (AVM) system.

The road right behind / beside / under the car is seen badly or not at all (the rear cameras look sideways-back,
the body hides the road next to the car) and the splat map shows hatched streaks and gaps there. But that road was
seen sharply by the front cameras a moment earlier. Every geometry update, each camera's road pixels (depth on the
ground plane, movers and their shadow zones excluded) are projected to a world-aligned grid that rolls with the car;
each cell keeps its sharpest view (smallest ground footprint, grazing angle included), and among similarly sharp views
the brighter one (passing shadows never stick). Small gaps are closed by push-pull from neighbouring cells only.

At render time, road pixels and holes of the virtual view are replaced by the mosaic: one continuous, sharp, colour-
consistent road everywhere around the car. Causal: only past camera frames are used.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from rv.compose.fill import push_pull


class GroundMosaic:
    def __init__(self, device: torch.device, cell: float = 0.05, half: float = 40.0, ground_tol: float = 0.2,
                 recenter_m: float = 10.0, fill_cells: int = 10):
        self.dev, self.c, self.half, self.tol, self.recenter, self.fill_cells = device, cell, half, ground_tol, recenter_m, fill_cells
        self.n = int(round(2 * half / cell))
        self.rgb = torch.zeros(self.n, self.n, 3, device=device)
        self.q = torch.full((self.n, self.n), 1e9, device=device)  # ground footprint of the kept view (m)
        self.origin = None  # world xy (float64) of cell (0, 0) corner
        self.filled, self.cover = None, None
        self.equalize = False

    def _place(self, ego_xy) -> None:
        want = np.round((np.asarray(ego_xy[:2], np.float64) - self.half) / self.c) * self.c
        if self.origin is None:
            self.origin = want
            return
        sh = np.round((want - self.origin) / self.c).astype(int)
        if np.abs(sh * self.c).max() < self.recenter:
            return
        sx, sy = int(sh[0]), int(sh[1])
        for name, fill in (("rgb", 0.0), ("q", 1e9)):
            a = getattr(self, name)
            b = torch.full_like(a, fill)
            if abs(sx) < self.n and abs(sy) < self.n:
                xs, xd = (slice(sx, None), slice(0, self.n - sx)) if sx >= 0 else (slice(0, self.n + sx), slice(-sx, None))
                ys, yd = (slice(sy, None), slice(0, self.n - sy)) if sy >= 0 else (slice(0, self.n + sy), slice(-sy, None))
                b[xd, yd] = a[xs, ys]
            setattr(self, name, b)
        self.origin = self.origin + np.array([sx, sy]) * self.c

    @torch.no_grad()
    def update(self, views: dict, ground_z: float, ego_xyz) -> None:
        """views: geometry source last_views with D (C x GH x GW, 0 = none), T_cw, K, rgb (C x GH x GW x 3), mov."""
        if views is None or "rgb" not in views:
            return
        self._place(ego_xyz)
        o = torch.tensor(self.origin, dtype=torch.float64, device=self.dev)
        D, T_cw, K, RGB, MOV = views["D"], views["T_cw"], views["K"], views["rgb"], views["mov"]
        C, GH, GW = D.shape
        vv, uu = torch.meshgrid(torch.arange(GH, device=self.dev) + 0.5, torch.arange(GW, device=self.dev) + 0.5, indexing="ij")
        for i in range(C):
            T_wc = torch.linalg.inv(T_cw[i].double())
            ray = torch.stack([(uu - K[i, 0, 2]) / K[i, 0, 0], (vv - K[i, 1, 2]) / K[i, 1, 1], torch.ones_like(uu)], -1)
            rw = ray @ T_wc[:3, :3].float().T
            cam = T_wc[:3, 3]
            d = D[i]
            pz = float(cam[2]) + rw[..., 2] * d
            ok = (d > 0) & ((pz - ground_z).abs() < self.tol) & ~MOV[i] & (rw[..., 2] < -1e-3)
            if not bool(ok.any()):
                continue
            px = (cam[0] - o[0]).float() + rw[..., 0] * d
            py = (cam[1] - o[1]).float() + rw[..., 1] * d
            ix = torch.floor(px / self.c).long()
            iy = torch.floor(py / self.c).long()
            ok &= (ix >= 0) & (iy >= 0) & (ix < self.n) & (iy < self.n)
            if not bool(ok.any()):
                continue
            cosg = (-rw[..., 2] / rw.norm(dim=-1)).clamp(min=0.05)  # grazing: footprint stretches by 1 / cos
            q = (d / K[i, 0, 0]) / cosg
            ix, iy, q, col = ix[ok], iy[ok], q[ok], RGB[i][ok]
            key = ix * self.n + iy
            # best (smallest footprint) sample per cell within this camera
            order = torch.argsort(key * 1e4 + q.clamp(max=9.9) * 1e3)
            key, q, col = key[order], q[order], col[order]
            first = torch.ones_like(key, dtype=torch.bool)
            first[1:] = key[1:] != key[:-1]
            key, q, col = key[first], q[first], col[first]
            q_old = self.q.view(-1)[key]
            c_old = self.rgb.view(-1, 3)[key]
            sharper = q < q_old * 0.9
            similar_brighter = (q < q_old * 1.6) & (col.mean(1) > c_old.mean(1) * 1.08)  # passing shadows don't stick
            take = sharper | similar_brighter
            k = key[take]
            self.q.view(-1)[k] = torch.minimum(q[take], q_old[take])
            self.rgb.view(-1, 3)[k] = col[take]
        have = (self.q < 1e8).float()
        k = 2 * self.fill_cells + 1
        self.cover = F.max_pool2d(have[None, None], k, 1, self.fill_cells)[0, 0]
        filled = push_pull(self.rgb, have, levels=5)
        if self.equalize:
            # W70: neighbouring regions come from different cameras / moments with slightly different brightness; the
            # "sharpest view wins" boundary between them is a stair-step line across the road. Replace the mosaic's
            # brightness below ~1 m scale by its ~6 m average: steps become invisible ramps, lane paint stays sharp.
            f = F.avg_pool2d(filled.permute(2, 0, 1)[None], 8)

            def blur(x, k):
                x = F.pad(x, (k // 2,) * 4, mode="replicate")
                return F.avg_pool2d(F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="replicate"), k, 1), k, 1)

            d = F.interpolate(blur(f, 15) - blur(f, 3), size=filled.shape[:2], mode="bilinear", align_corners=False)
            filled = (filled + d[0].permute(1, 2, 0)).clamp(0, 1)
        self.filled = filled

    @torch.no_grad()
    def render(self, K: torch.Tensor, T_wc: np.ndarray, H: int, W: int, ground_z: float, max_d: float = 60.0):
        """-> (colour H x W x 3, valid H x W bool, plane depth H x W) of the mosaic seen from the virtual camera."""
        if self.filled is None:
            z = torch.zeros(H, W, device=self.dev)
            return torch.zeros(H, W, 3, device=self.dev), z.bool(), z
        Tw = torch.tensor(T_wc, dtype=torch.float64, device=self.dev)
        vv, uu = torch.meshgrid(torch.arange(H, device=self.dev) + 0.5, torch.arange(W, device=self.dev) + 0.5, indexing="ij")
        ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
        rw = ray @ Tw[:3, :3].float().T
        cam = Tw[:3, 3]
        t = (ground_z - float(cam[2])) / rw[..., 2].clamp(max=-1e-4)  # camera-z depth of the ground plane
        px = (cam[0] - self.origin[0]).float() + rw[..., 0] * t
        py = (cam[1] - self.origin[1]).float() + rw[..., 1] * t
        size = self.n * self.c
        grid = torch.stack([py / size * 2 - 1, px / size * 2 - 1], -1)[None]  # (x -> cols = iy, y -> rows = ix)
        col = F.grid_sample(self.filled.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        cov = F.grid_sample(self.cover[None, None], grid, mode="bilinear", align_corners=False)[0, 0]
        valid = (rw[..., 2] < -1e-3) & (t < max_d) & (cov > 0.5) & (px >= 0) & (py >= 0) & (px < size) & (py < size)
        return col.clamp(0, 1), valid, t
