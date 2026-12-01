"""Isotropic Gaussian splat rasterizer in plain PyTorch (runs on MPS, CUDA, or CPU).

Not a full 3DGS rasterizer: each Gaussian becomes a screen-space disc of fragments, a z-buffer pass
keeps the front surface, and fragments within a depth tolerance of it are blended with Gaussian weights.
Remaining small holes are filled by normalised convolution. Swap for gsplat (CUDA) or a Metal kernel
when anisotropic Gaussians and proper alpha compositing are needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

_OFFSETS: dict[tuple[int, str], torch.Tensor] = {}


def _disc(r: int, device: torch.device) -> torch.Tensor:
    key = (r, str(device))
    if key not in _OFFSETS:
        g = torch.arange(-r, r + 1)
        dy, dx = torch.meshgrid(g, g, indexing="ij")
        m = dx * dx + dy * dy <= r * r + r
        _OFFSETS[key] = torch.stack([dx[m], dy[m]], 1).to(device)
    return _OFFSETS[key]


@dataclass
class RenderOut:
    rgb: torch.Tensor  # H x W x 3, float 0..1
    alpha: torch.Tensor  # H x W
    depth: torch.Tensor  # H x W (inf where empty)
    n_visible: int
    n_fragments: int


def render(
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    radius: torch.Tensor,
    K: torch.Tensor,
    T_cam_world: torch.Tensor,
    width: int,
    height: int,
    opacity: torch.Tensor | None = None,
    max_radius_px: int = 7,
    depth_tol: float = 0.04,
    fill_holes: int = 2,
    near: float = 0.3,
) -> RenderOut:
    dev = xyz.device
    p = xyz @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z = p[:, 2]
    front = z > near
    p, z, c, rad = p[front], z[front], rgb[front], radius[front]
    op = opacity[front] if opacity is not None else None
    u = K[0, 0] * p[:, 0] / z + K[0, 2]
    v = K[1, 1] * p[:, 1] / z + K[1, 2]
    r_px = (K[0, 0] * rad / z).clamp(0.5, max_radius_px)
    vis = (u > -r_px) & (u < width + r_px) & (v > -r_px) & (v < height + r_px)
    u, v, z, c, r_px = u[vis], v[vis], z[vis], c[vis], r_px[vis]
    op = op[vis] if op is not None else torch.ones_like(z)
    n_vis = int(z.shape[0])

    rc = r_px.ceil().long()
    pix_l, z_l, w_l, src_l = [], [], [], []
    for r in range(1, max_radius_px + 1):
        sel = torch.nonzero(rc == r).squeeze(1)
        if sel.numel() == 0:
            continue
        off = _disc(r - 1 if r > 1 else 0, dev)  # r_px in (r-1, r] -> disc of radius r-1 covers it
        pu = (u[sel].round().long()[:, None] + off[None, :, 0]).reshape(-1)
        pv = (v[sel].round().long()[:, None] + off[None, :, 1]).reshape(-1)
        src = sel[:, None].expand(-1, off.shape[0]).reshape(-1)
        ok = (pu >= 0) & (pu < width) & (pv >= 0) & (pv < height)
        pu, pv, src = pu[ok], pv[ok], src[ok]
        d2 = (pu.float() - u[src]) ** 2 + (pv.float() - v[src]) ** 2
        sigma = (r_px[src] * 0.6).clamp(min=0.5)
        pix_l.append(pv * width + pu)
        z_l.append(z[src])
        w_l.append(op[src] * torch.exp(-d2 / (2 * sigma * sigma)))
        src_l.append(src)

    n_pix = width * height
    if not pix_l:
        return RenderOut(torch.zeros(height, width, 3, device=dev), torch.zeros(height, width, device=dev),
                         torch.full((height, width), float("inf"), device=dev), 0, 0)
    pix, fz, fw, src = torch.cat(pix_l), torch.cat(z_l), torch.cat(w_l), torch.cat(src_l)

    zbuf = torch.full((n_pix,), float("inf"), device=dev).scatter_reduce_(0, pix, fz, "amin")
    keep = fz <= zbuf[pix] * (1 + depth_tol) + 0.05
    pix, fw, src = pix[keep], fw[keep], src[keep]
    acc = torch.zeros(n_pix, 3, device=dev).index_add_(0, pix, c[src] * fw[:, None])
    wsum = torch.zeros(n_pix, device=dev).index_add_(0, pix, fw)

    acc = acc.view(height, width, 3).permute(2, 0, 1)[None]
    wsum = wsum.view(1, 1, height, width)
    zimg = zbuf.view(1, 1, height, width)
    for _ in range(fill_holes):  # normalised convolution into pixels with little weight
        hole = wsum < 0.3
        if not bool(hole.any()):
            break
        acc_b = F.avg_pool2d(acc, 3, 1, 1)
        w_b = F.avg_pool2d(wsum, 3, 1, 1)
        # same as the Metal/CUDA path (raster_metal.finish): empty pixels stay inf until a neighbour fills them
        z_b = -F.max_pool2d(-torch.where(torch.isinf(zimg), torch.full_like(zimg, 1e9), zimg), 3, 1, 1)
        acc = torch.where(hole, acc_b, acc)
        wsum = torch.where(hole, w_b, wsum)
        zimg = torch.where(hole & torch.isinf(zimg) & (z_b < 1e9), z_b, zimg)
    out = (acc / wsum.clamp(min=1e-6))[0].permute(1, 2, 0)
    alpha = (wsum[0, 0] / 0.5).clamp(0, 1)
    zimg = torch.where(zimg >= 1e9, torch.full_like(zimg, float("inf")), zimg)
    return RenderOut(out.clamp(0, 1), alpha, zimg[0, 0], n_vis, int(pix.shape[0]))
