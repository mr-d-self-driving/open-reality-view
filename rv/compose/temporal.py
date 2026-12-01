"""Temporal memory for generated pixels: reproject the previous final frame into the current view.

Generated content (painter / diffusion fill of areas no camera saw) is otherwise re-invented every frame and
shimmers. Here the previous output is warped with the rendered depth and the two virtual-camera poses (static
scene: depth-consistent reprojection; sky / no geometry: direction only) and blended into the pixels the
generator owns, so a fill, once made, stays put as the camera moves (TAA-style accumulation). Real camera pixels
are never touched. Causal: only the previous output is used.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class TemporalHistory:
    def __init__(self, alpha: float = 0.85, depth_tol: float = 0.05, alpha_observed: float = 0.0):
        self.alpha, self.tol, self.alpha_obs = alpha, depth_tol, alpha_observed
        self.prev = None  # (img H x W x 3, depth H x W, T_wc 4 x 4, K 3 x 3)

    def reset(self) -> None:
        self.prev = None

    @torch.no_grad()
    def warp(self, depth: torch.Tensor, T_wc: torch.Tensor, K: torch.Tensor):
        """depth H x W (inf = no geometry), T_wc 4x4 of the current virtual camera -> (history H x W x 3, valid H x W)."""
        if self.prev is None:
            return None, None
        img_p, depth_p, T_wc_p, K_p = self.prev
        H, W = depth.shape
        dev = depth.device
        vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
        ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
        geo = torch.isfinite(depth)
        d = torch.where(geo, depth, torch.ones_like(depth))
        # relative pose current -> previous camera (small numbers: no km-scale world coordinates on the GPU)
        T_pc = torch.linalg.inv(T_wc_p.double()) @ T_wc.double()
        R, t = T_pc[:3, :3].float(), T_pc[:3, 3].float()
        q_geo = (ray * d[..., None]) @ R.T + t  # point in the previous camera
        q_sky = ray @ R.T  # direction only (at infinity)
        q = torch.where(geo[..., None], q_geo, q_sky)
        z = q[..., 2]
        u = K_p[0, 0] * q[..., 0] / z.clamp(min=1e-3) + K_p[0, 2]
        v = K_p[1, 1] * q[..., 1] / z.clamp(min=1e-3) + K_p[1, 2]
        inb = (z > 1e-3) & (u >= 0) & (v >= 0) & (u <= W - 1) & (v <= H - 1)
        grid = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)[None]
        hist = F.grid_sample(img_p.permute(2, 0, 1)[None], grid, mode="bicubic", align_corners=True)[0].permute(1, 2, 0).clamp(0, 1)
        dp = depth_p.clone()
        dp_s = F.grid_sample(torch.where(torch.isfinite(dp), dp, torch.full_like(dp, 1e9))[None, None], grid,
                             mode="nearest", align_corners=True)[0, 0]
        ok_geo = geo & (dp_s < 1e8) & ((dp_s - z).abs() <= self.tol * z + 0.1)  # same surface seen last frame
        ok_sky = ~geo & (dp_s >= 1e8)  # sky both times
        return hist, inb & (ok_geo | ok_sky)

    @torch.no_grad()
    def blend(self, gen: torch.Tensor, hist, valid, own: torch.Tensor) -> torch.Tensor:
        """gen H x W x 3 current output; own H x W (1 = pixel belongs to the generator, 0 = real photo).
        Generator pixels: history dominates (alpha). Real photo pixels: TAA with neighbourhood clamping (history
        clamped to the current 3x3 colour range) at alpha_observed: removes texture-switching shimmer, never
        drags in colours the current photo does not show (no ghosting, stays pixel-accurate)."""
        if hist is None:
            return gen
        own = own.float()
        if self.alpha_obs > 0:
            g = gen.permute(2, 0, 1)[None]
            lo = -F.max_pool2d(-g, 3, 1, 1)[0].permute(1, 2, 0)
            hi = F.max_pool2d(g, 3, 1, 1)[0].permute(1, 2, 0)
            hist = torch.where(own[..., None] > 0.5, hist, torch.minimum(torch.maximum(hist, lo), hi))
        a = own * self.alpha + (1 - own) * self.alpha_obs
        w = (valid.float() * a)[..., None]
        return gen * (1 - w) + hist * w

    def push(self, img: torch.Tensor, depth: torch.Tensor, T_wc: torch.Tensor, K: torch.Tensor) -> None:
        self.prev = (img.detach(), depth.detach(), T_wc.detach().clone(), K.detach().clone())
