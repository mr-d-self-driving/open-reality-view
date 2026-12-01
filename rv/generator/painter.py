"""Painter v1: one-step image generator on top of the splat render (render + alpha + depth -> photo).

A compact U-Net (one forward pass per frame). v2 adds the warped previous output + noise (Tesla's
"previous generation + noise" loop), the MeanFlow objective and Self Forcing rollouts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Res(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Painter(nn.Module):
    def __init__(self, cin: int = 5, ch=(48, 96, 192, 320)):
        super().__init__()
        self.inp = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([Res(c, co), Res(co, co), nn.Conv2d(co, co, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity()]))
            c = co
        self.mid = nn.Sequential(Res(c, c), Res(c, c))
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(nn.ModuleList([Res(c + co, co), Res(co, co)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    @staticmethod
    def make_input(rgb: torch.Tensor, alpha: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """rgb B3HW 0..1, alpha B1HW, depth B1HW metres (0/inf = empty) -> network input."""
        d = torch.where(torch.isfinite(depth) & (depth > 0), depth, torch.full_like(depth, 200.0))
        logd = (torch.log(d.clamp(0.5, 200.0)) - 2.5) / 1.5
        return torch.cat([rgb * 2 - 1, alpha * 2 - 1, logd], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        skips = []
        for r1, r2, dn in self.down:
            h = r2(r1(h))
            skips.append(h)
            h = dn(h)
        h = self.mid(h)
        for (r1, r2), s in zip(self.up, reversed(skips[:-1])):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)  # no grid artifacts
            h = r2(r1(torch.cat([h, s], 1)))
        return torch.sigmoid(self.out(h))


class PatchDiscriminator(nn.Module):
    """PatchGAN (70x70-style) with spectral norm: judges local realism, which sharpens the painter."""

    def __init__(self, cin: int = 3, ch: int = 64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(cin, ch, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 4, ch * 8, 4, 1, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 8, 1, 4, 1, 1)),
        )

    def forward(self, x):
        return self.net(x * 2 - 1)
