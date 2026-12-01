"""Category-free moving-object detection from scene change (W47).

A moving thing is whatever now occupies space the map had already seen through. Each update, the static map built
so far is projected into every camera (z-buffer at the depth grid, closed with a small min-filter so gaps in the map
never read as "seen through"). A camera pixel whose measured depth is clearly nearer than the map surface there
(both relatively and absolutely) has something new in front of known background: a car, a bus, a person, a cart.
Those pixels go to the current-moment layer and never into the permanent map; anything that keeps showing up in the
same place without contradicting the map becomes static as usual. No class list, no boxes, works with or without
LiDAR. Causal: only the map built from earlier frames is used.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def map_depth(xyz: torch.Tensor, T_cw: torch.Tensor, K: torch.Tensor, H: int, W: int, close: int = 5) -> torch.Tensor:
    """Depth (camera z) of the nearest map point per pixel, +inf where the map has nothing. xyz N x 3 world."""
    pc = xyz @ T_cw[:3, :3].T.float() + T_cw[:3, 3].float()
    z = pc[:, 2]
    keep = z > 0.5
    pc, z = pc[keep], z[keep]
    u = (K[0, 0] * pc[:, 0] / z + K[0, 2]).floor().long()
    v = (K[1, 1] * pc[:, 1] / z + K[1, 2]).floor().long()
    ok = (u >= 0) & (v >= 0) & (u < W) & (v < H)
    D = torch.full((H * W,), float("inf"), device=xyz.device)
    D.scatter_reduce_(0, (v[ok] * W + u[ok]), z[ok], "amin")
    D = D.view(H, W)
    if close > 1:  # gaps in a sparse map must not look like free space: take the nearest surface around each pixel
        D = -F.max_pool2d(-D[None, None], close, 1, close // 2)[0, 0]
    return D


@torch.no_grad()
def changed_mask(D_obs: torch.Tensor, D_map: torch.Tensor, rel: float = 0.12, abs_m: float = 0.6,
                 open_px: int = 3, grow_px: int = 2) -> torch.Tensor:
    """Pixels with something new in front of known map surface. D_obs H x W (<= 0 / BIG = none)."""
    ok = (D_obs > 0.3) & (D_obs < 1e3) & torch.isfinite(D_map)
    new = ok & (D_obs < D_map * (1 - rel) - abs_m)
    m = new.float()[None, None]
    if open_px > 1:  # remove single noisy pixels (morphological opening)
        m = -F.max_pool2d(-m, open_px, 1, open_px // 2)
        m = F.max_pool2d(m, open_px, 1, open_px // 2)
    if grow_px > 0:  # and take the object's fringe with it
        m = F.max_pool2d(m, 2 * grow_px + 1, 1, grow_px)
    return m[0, 0] > 0


def map_points_near(gmap, ego_xyz: torch.Tensor, radius: float = 60.0, max_pts: int = 4_000_000) -> torch.Tensor:
    """Static map points within radius (BEV) of the ego car, subsampled to max_pts."""
    st = gmap.visible_static() if hasattr(gmap, "visible_static") else gmap.static
    xyz = st.xyz
    if xyz.shape[0] == 0:
        return xyz
    near = (xyz[:, :2] - ego_xyz[:2]).norm(dim=1) < radius
    xyz = xyz[near]
    if xyz.shape[0] > max_pts:
        xyz = xyz[torch.randperm(xyz.shape[0], device=xyz.device)[:max_pts]]
    return xyz


@torch.no_grad()
def grow_region(mask: torch.Tensor, D: torch.Tensor, iters: int = 24, rel: float = 0.06,
                allow: torch.Tensor | None = None) -> torch.Tensor:
    """Spread seed pixels over the rest of their object: a neighbour joins when its depth is within `rel` of the
    region's local mean depth (stops at depth edges, e.g. object -> road / background)."""
    m = mask.float()[None, None]
    d = torch.where((D > 0.3) & (D < 1e3), D, torch.zeros_like(D))[None, None]
    has = (d > 0).float()
    if allow is not None:  # e.g. above the road only, so a car's region never leaks into the asphalt it stands on
        has = has * allow.float()[None, None]
    for _ in range(iters):
        num = F.avg_pool2d(d * m, 3, 1, 1)
        den = F.avg_pool2d(m, 3, 1, 1)
        mean = num / den.clamp(min=1e-6)
        cand = (den > 0) & (has > 0) & ((d - mean).abs() < rel * mean)
        new = torch.maximum(m, cand.float())
        if torch.equal(new, m):
            break
        m = new
    return m[0, 0] > 0
