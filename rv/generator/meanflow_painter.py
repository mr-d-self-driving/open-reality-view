"""Tesla-style one-step generator: conditional MeanFlow, autoregressive on its own previous output.

Musk (22 Nov 2026): Reality View is a conditional mean-flow model that "takes the previous Reality View
output, adds noise, and denoises it into the current view". Ours is conditioned on our textured render
(the pixel-accurate part) + coverage + depth, and on the previous frame.

MeanFlow (Geng et al. 2025): flow z_t = (1 - t) x + t eps, instantaneous velocity v = eps - x. The network
predicts the AVERAGE velocity u(z_t, r, t) over [r, t]; training target from the MeanFlow identity
    u_tgt = v - (t - r) * d/dt u(z_t, r, t),   d/dt along (dz/dt, dr/dt, dt/dt) = (v, 0, 1),
computed here with a finite difference (two forward passes; robust on MPS). One-step sampling from t to r:
    x_r = z_t - (t - r) * u(z_t, r, t).
Inference à la Tesla: z_tau = (1 - tau) * prev_frame + tau * eps, then one step to r = 0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rv.generator.painter import Res


def time_embed(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class FiLMRes(nn.Module):
    """Residual block whose GroupNorm is modulated by the (r, t) embedding."""

    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.res = Res(cin, cout)
        self.film = nn.Linear(emb, cout * 2)

    def forward(self, x, e):
        h = self.res(x)
        s, b = self.film(e).chunk(2, 1)
        return h * (1 + s[..., None, None]) + b[..., None, None]


class MeanFlowPainter(nn.Module):
    """Input: noisy image z (3) + condition (render 3, alpha 1, log-depth 1, prev frame 3) -> average velocity u (3)."""

    def __init__(self, ch=(64, 128, 256, 384), emb: int = 256, cond_ch: int = 8):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(256, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(3 + cond_ch, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([FiLMRes(c, co, emb), FiLMRes(co, co, emb),
                                            nn.Conv2d(co, co, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity()]))
            c = co
        self.mid = nn.ModuleList([FiLMRes(c, c, emb), FiLMRes(c, c, emb)])
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(nn.ModuleList([FiLMRes(c + co, co, emb), FiLMRes(co, co, emb)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, cond, r, t):
        e = self.emb(torch.cat([time_embed(t), time_embed(t - r)], 1))
        h = self.inp(torch.cat([z, cond], 1))
        skips = []
        for b1, b2, dn in self.down:
            h = b2(b1(h, e), e)
            skips.append(h)
            h = dn(h)
        for blk in self.mid:
            h = blk(h, e)
        for (b1, b2), s in zip(self.up, reversed(skips[:-1])):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = b2(b1(torch.cat([h, s], 1), e), e)
        return self.out(h)

    @staticmethod
    def make_cond(rgb, alpha, depth, prev) -> torch.Tensor:
        d = torch.where(torch.isfinite(depth) & (depth > 0), depth, torch.full_like(depth, 200.0))
        logd = (torch.log(d.clamp(0.5, 200.0)) - 2.5) / 1.5
        return torch.cat([rgb * 2 - 1, alpha * 2 - 1, logd, prev * 2 - 1], 1)

    def meanflow_loss(self, x, cond, p_rt_equal: float = 0.5, fd: float = 1e-3):
        """x: B x 3 x H x W target in [-1, 1]. Returns (loss, one-step sample for perceptual losses)."""
        B, dev = x.shape[0], x.device
        t = torch.sigmoid(torch.randn(B, device=dev) * 1.0 - 0.4)  # logit-normal
        r = torch.sigmoid(torch.randn(B, device=dev) * 1.0 - 0.4)
        t, r = torch.maximum(t, r), torch.minimum(t, r)
        eq = torch.rand(B, device=dev) < p_rt_equal
        r = torch.where(eq, t, r)
        eps = torch.randn_like(x)
        z = (1 - t)[:, None, None, None] * x + t[:, None, None, None] * eps
        v = eps - x
        u = self(z, cond, r, t)
        with torch.no_grad():  # total derivative along (v, 0, 1) by finite difference
            u2 = self(z + fd * v, cond, r, t + fd)
            dudt = (u2 - u.detach()) / fd
            u_tgt = v - (t - r)[:, None, None, None] * dudt
        err = (u - u_tgt) ** 2
        w = 1.0 / (err.mean(dim=(1, 2, 3), keepdim=True).detach() + 1e-3) ** 0.5  # adaptive loss weighting
        loss = (w * err).mean()
        x_hat = z - t[:, None, None, None] * self(z, cond, torch.zeros_like(t), t)  # one step to r = 0
        return loss, x_hat

    @torch.no_grad()
    def sample(self, cond, prev: torch.Tensor | None = None, tau: float = 1.0, generator=None):
        """One network evaluation. prev (B x 3 x H x W in [-1, 1]) + noise at level tau (Tesla's trick),
        or pure noise when prev is None / tau = 1."""
        B, _, H, W = cond.shape
        eps = torch.randn(B, 3, H, W, device=cond.device, generator=generator)
        z = eps if prev is None else (1 - tau) * prev + tau * eps
        t = torch.full((B,), tau if prev is not None else 1.0, device=cond.device)
        return (z - t[:, None, None, None] * self(z, cond, torch.zeros_like(t), t)).clamp(-1, 1)
