"""Painter v3 (AVM-style): "reconstruct what the context supports, imagine the rest".

Besides our textured render (which already reconstructs the supported part pixel-exactly), the model
attends to the raw context camera frames, each patch tagged with its camera ray. Ray encoding follows the
spirit of AVM (pixel-aligned rays + metric translation): Plücker coordinates (direction, moment) of every
patch's ray, expressed in the target (virtual) camera frame. Unseen regions are generated consistently with
what other cameras saw (e.g. the far side of a car seen earlier by another camera).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rv.generator.painter import Res


def plucker_rays(K: torch.Tensor, T_ref_cam: torch.Tensor, h: int, w: int, H: int, W: int) -> torch.Tensor:
    """Per-patch Plücker rays (B x 6 x h x w) of a camera with intrinsics K (for an H x W image), pose
    T_ref_cam (camera -> reference frame). Translation is metric, so baselines are encoded."""
    dev = K.device
    B = K.shape[0]
    ys = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (H / h)
    xs = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (W / w)
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    d = torch.stack([(uu[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None],
                     (vv[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None],
                     torch.ones(B, h, w, device=dev)], 1)  # B x 3 x h x w camera rays
    d = torch.einsum("bij,bjhw->bihw", T_ref_cam[:, :3, :3], d)
    d = d / d.norm(dim=1, keepdim=True)
    o = T_ref_cam[:, :3, 3, None, None].expand_as(d)
    return torch.cat([d, torch.cross(o, d, dim=1)], 1)


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x, ctx):
        h = self.n1(x)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]
        x = x + self.cross(self.n2(x), ctx, ctx, need_weights=False)[0]
        return x + self.mlp(self.n3(x))


class ContextPainter(nn.Module):
    def __init__(self, ch=(64, 128, 256), dim: int = 256, depth: int = 4):
        super().__init__()
        self.inp = nn.Conv2d(5, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        c = ch[0]
        for co in ch:
            self.down.append(nn.ModuleList([Res(c, co), Res(co, co), nn.Conv2d(co, co, 3, stride=2, padding=1)]))
            c = co
        self.to_tok = nn.Conv2d(c, dim, 1)
        # context encoder: shared conv stem to 1/8 resolution tokens
        self.ctx_enc = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(128, dim, 4, 2, 1), nn.SiLU(), nn.Conv2d(dim, dim, 3, padding=1))
        self.ray_tgt = nn.Linear(6, dim)
        self.ray_ctx = nn.Linear(6, dim)
        self.blocks = nn.ModuleList([_Block(dim) for _ in range(depth)])
        self.from_tok = nn.Conv2d(dim, c, 1)
        self.up = nn.ModuleList()
        for co in reversed(ch):
            self.up.append(nn.ModuleList([Res(c + co, co), Res(co, co)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x: torch.Tensor, K_t: torch.Tensor, ctx: torch.Tensor, K_c: torch.Tensor,
                T_t_c: torch.Tensor) -> torch.Tensor:
        """x: B x 5 x H x W (Painter.make_input of the render); K_t: B x 3 x 3 target intrinsics;
        ctx: B x N x 3 x h x w context frames (0..1); K_c: B x N x 3 x 3; T_t_c: B x N x 4 x 4 context camera
        -> target camera. Returns B x 3 x H x W."""
        B, _, H, W = x.shape
        h = self.inp(x)
        skips = []
        for r1, r2, dn in self.down:
            h = r2(r1(h))
            skips.append(h)
            h = dn(h)
        tok = self.to_tok(h)  # B x dim x h8 x w8
        h8, w8 = tok.shape[-2:]
        eye = torch.eye(4, device=x.device).expand(B, 4, 4)
        tok = tok + self.ray_tgt(plucker_rays(K_t, eye, h8, w8, H, W).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        tok = tok.flatten(2).transpose(1, 2)  # B x L x dim

        N, _, hc, wc = ctx.shape[1:]
        cf = self.ctx_enc(ctx.flatten(0, 1) * 2 - 1)  # (B N) x dim x hc8 x wc8
        rays = plucker_rays(K_c.flatten(0, 1), T_t_c.flatten(0, 1), cf.shape[-2], cf.shape[-1], hc, wc)
        cf = cf + self.ray_ctx(rays.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        cf = cf.flatten(2).transpose(1, 2).reshape(B, -1, cf.shape[1])  # B x (N L_c) x dim

        for blk in self.blocks:
            tok = blk(tok, cf)
        h = self.from_tok(tok.transpose(1, 2).reshape(B, -1, h8, w8))
        for (r1, r2), s in zip(self.up, reversed(skips)):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = r2(r1(torch.cat([h, s], 1)))
        return torch.sigmoid(self.out(h))
