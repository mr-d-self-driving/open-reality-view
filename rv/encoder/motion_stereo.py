"""Motion stereo for camera-only footage: depth from the same camera at two times with a known baseline.

The car's own motion (telemetry + calibration) gives the relative pose between frame t and t-k, so a
plane sweep over depth hypotheses is a real geometric (metric) stereo search. The AI depth is the prior:
the search is restricted to a band around it, and it stays in charge where stereo is unreliable (low
parallax near the focus of expansion, moving objects, textureless surfaces).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gray(img: torch.Tensor) -> torch.Tensor:
    return (img * torch.tensor([0.299, 0.587, 0.114], device=img.device).view(1, 3, 1, 1)).sum(1, keepdim=True)


def _zncc_cost(a: torch.Tensor, b: torch.Tensor, win: int = 7) -> torch.Tensor:
    """1 - ZNCC over win x win windows (a, b: N x 1 x H x W) -> N x 1 x H x W, 0 = perfect match."""
    pad = win // 2
    mu_a, mu_b = F.avg_pool2d(a, win, 1, pad), F.avg_pool2d(b, win, 1, pad)
    va = F.avg_pool2d(a * a, win, 1, pad) - mu_a ** 2
    vb = F.avg_pool2d(b * b, win, 1, pad) - mu_b ** 2
    cov = F.avg_pool2d(a * b, win, 1, pad) - mu_a * mu_b
    return 1 - cov / (va.clamp(min=1e-6) * vb.clamp(min=1e-6)).sqrt()


@torch.no_grad()
def plane_sweep(cur: torch.Tensor, prev: torch.Tensor, K: torch.Tensor, T_prev_cur: torch.Tensor,
                prior: torch.Tensor, band: float = 0.35, n: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """cur/prev: 1 x 3 x H x W (0..1); K 3 x 3; T_prev_cur: 4 x 4 (current camera -> previous camera);
    prior: H x W metric depth (0 = none). Returns (depth H x W, confidence H x W in 0..1)."""
    dev = cur.device
    H, W = prior.shape
    g_cur, g_prev = _gray(cur), _gray(prev)
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)  # H x W x 3
    p0 = prior.clamp(min=0.5)
    # hypotheses: inverse-depth band around the prior
    s = torch.linspace(-1, 1, n, device=dev)
    inv = (1 / p0)[None] * (1 + band * s[:, None, None])  # n x H x W
    d = 1 / inv.clamp(min=1e-3)
    pts = ray[None] * d[..., None]  # n x H x W x 3
    q = pts @ T_prev_cur[:3, :3].T + T_prev_cur[:3, 3]
    z = q[..., 2].clamp(min=1e-3)
    u = K[0, 0] * q[..., 0] / z + K[0, 2]
    v = K[1, 1] * q[..., 1] / z + K[1, 2]
    grid = torch.stack([u / W * 2 - 1, v / H * 2 - 1], -1)  # n x H x W x 2
    warped = F.grid_sample(g_prev.expand(n, -1, -1, -1), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    cost = _zncc_cost(g_cur.expand(n, -1, -1, -1), warped)[:, 0]  # n x H x W
    inside = (grid.abs() <= 1).all(-1) & (q[..., 2] > 0.3)
    cost = torch.where(inside, cost, torch.full_like(cost, 2.0))
    best = cost.argmin(0)
    c_best = cost.gather(0, best[None])[0]
    # sub-hypothesis refinement (parabola) and confidence from the cost curve's distinctiveness
    b0, b2 = (best - 1).clamp(0, n - 1), (best + 1).clamp(0, n - 1)
    cm, cp = cost.gather(0, b0[None])[0], cost.gather(0, b2[None])[0]
    denom = (cm - 2 * c_best + cp).clamp(min=1e-6)
    off = ((cm - cp) / (2 * denom)).clamp(-0.5, 0.5)
    idx = best.float() + off
    inv_best = (1 / p0) * (1 + band * (idx / (n - 1) * 2 - 1))
    depth = 1 / inv_best.clamp(min=1e-3)
    sharp = (cost.mean(0) - c_best).clamp(min=0)  # how much better than average the best match is
    conf = ((sharp - 0.15) / 0.35).clamp(0, 1) * (c_best < 0.4).float() * (best > 0).float() * (best < n - 1).float()
    return depth, conf
