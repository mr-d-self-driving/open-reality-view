"""World-space appearance cache: distil the final (Difix-refined) frames back into the 3D scene (Difix3D+ idea, online).

Anchoring (W31 lesson): an unanchored cache is a feedback loop: whatever the fixer hallucinates (road markings, shop
signs, a purple tint) is baked in and reinforced. So only a bounded correction (|delta| <= max_delta) relative to the
real observed colour is cached, with each frame's mean tint removed: it removes splat noise, it cannot repaint.

A per-frame image fixer invents a slightly different car / wall texture every frame (flicker), and averaging its
outputs in screen space only blurs. Instead, after each refined frame, every visible Gaussian receives the refined
colour at its pixel (occlusion-tested against the rendered depth), accumulated per world voxel (hash on the GPU).
Next frame the Gaussians are rendered with the cached colour, so the fixer starts from content it already produced,
changes little, and the scene converges to one consistent appearance that every later view shares. Floaters take
the colour of what lies behind them and disappear visually.

Keys are world voxels (cell_m); entries not refreshed for max_age_s are dropped. Moving objects change cell every
frame and therefore never use stale entries (they are handled by the screen-space stabiliser). Causal.
"""

from __future__ import annotations

import torch

_P1, _P2 = 73856093, 19349663  # spatial hash primes (cells packed exactly when coordinates fit in 21 bits)


class AppearanceCache:
    def __init__(self, device: torch.device, cell_m: float = 0.05, beta: float = 0.3, strength: float = 1.0,
                 depth_tol: float = 0.03, max_age_s: float = 60.0, min_w: float = 0.5, max_delta: float = 0.1):
        self.dev, self.cell, self.beta, self.strength = device, cell_m, beta, strength
        self.tol, self.max_age, self.min_w, self.max_delta = depth_tol, max_age_s, min_w, max_delta
        self.keys = torch.zeros(0, dtype=torch.long, device=device)  # sorted
        self.rgb = torch.zeros(0, 3, device=device)
        self.w = torch.zeros(0, device=device)
        self.t = torch.zeros(0, dtype=torch.float64, device=device)
        self.origin = None

    def __len__(self) -> int:
        return len(self.keys)

    def _key(self, xyz: torch.Tensor) -> torch.Tensor:
        if self.origin is None:
            self.origin = xyz[:1].detach().double().mean(0) if len(xyz) else torch.zeros(3, dtype=torch.float64, device=self.dev)
        c = torch.floor((xyz.double() - self.origin) / self.cell).long() + (1 << 20)  # 21-bit per axis, +-52 km at 5 cm
        return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]

    def _find(self, k: torch.Tensor):
        if len(self.keys) == 0:
            return torch.zeros_like(k), torch.zeros_like(k, dtype=torch.bool)
        i = torch.searchsorted(self.keys, k).clamp(max=len(self.keys) - 1)
        return i, self.keys[i] == k

    @torch.no_grad()
    def apply(self, xyz: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """Colours to render: observed rgb pulled to the cached refined colour where one exists."""
        if len(self.keys) == 0 or len(xyz) == 0:
            return rgb
        i, hit = self._find(self._key(xyz))
        w = torch.where(hit, (self.w[i] / self.min_w).clamp(max=1.0) * self.strength, torch.zeros_like(self.w[i]))
        return (rgb + self.rgb[i] * w[:, None]).clamp(0, 1)  # bounded correction on top of the real observed colour

    @torch.no_grad()
    def update(self, xyz: torch.Tensor, obs_rgb: torch.Tensor, img: torch.Tensor, depth: torch.Tensor, K: torch.Tensor,
               T_cw: torch.Tensor, t: float, mask: torch.Tensor | None = None) -> int:
        """xyz N x 3 world Gaussians that were rendered; img H x W x 3 final refined frame; depth H x W of the render;
        T_cw 4x4 world -> camera (float32 ok: we only need pixel accuracy); mask H x W bool pixels allowed to write."""
        H, W = depth.shape
        T64 = T_cw.double()
        pc = (xyz.double() @ T64[:3, :3].T + T64[:3, 3]).float()
        z = pc[:, 2]
        u = (K[0, 0] * pc[:, 0] / z.clamp(min=1e-3) + K[0, 2]).floor().long()
        v = (K[1, 1] * pc[:, 1] / z.clamp(min=1e-3) + K[1, 2]).floor().long()
        ok = (z > 0.3) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
        idx = torch.nonzero(ok).squeeze(1)
        u, v, z = u[idx], v[idx], z[idx]
        d = depth[v, u]
        vis = torch.isfinite(d) & (z <= d * (1 + self.tol) + 0.05)  # front-most surface at this pixel
        if mask is not None:
            vis &= mask[v, u]
        idx, u, v = idx[vis], u[vis], v[vis]
        if len(idx) == 0:
            return 0
        # anchored: store the refined colour as a bounded correction of the real observed colour, with the frame's
        # mean tint removed (an unanchored cache feeds back: hallucinated markings / signs / colour drift get baked in)
        col = img[v, u] - obs_rgb[idx]
        col = (col - col.mean(0, keepdim=True)).clamp(-self.max_delta, self.max_delta)
        k = self._key(xyz[idx])
        uk, inv = torch.unique(k, return_inverse=True)
        n = torch.zeros(len(uk), device=self.dev).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
        c = torch.zeros(len(uk), 3, device=self.dev).index_add_(0, inv, col) / n[:, None]
        i, hit = self._find(uk)
        # existing cells: EMA towards the new refined colour; new cells: inserted
        if hit.any():
            ih = i[hit]
            self.rgb[ih] = self.rgb[ih] * (1 - self.beta) + c[hit] * self.beta
            self.w[ih] = (self.w[ih] + self.beta).clamp(max=1.0)
            self.t[ih] = t
        new = ~hit
        if new.any():
            keys = torch.cat([self.keys, uk[new]])
            order = torch.argsort(keys)
            self.keys = keys[order]
            self.rgb = torch.cat([self.rgb, c[new]])[order]
            self.w = torch.cat([self.w, torch.full((int(new.sum()),), self.beta, device=self.dev)])[order]
            self.t = torch.cat([self.t, torch.full((int(new.sum()),), t, dtype=torch.float64, device=self.dev)])[order]
        keep = self.t > t - self.max_age
        if not keep.all():
            self.keys, self.rgb, self.w, self.t = self.keys[keep], self.rgb[keep], self.w[keep], self.t[keep]
        return int(len(uk))
