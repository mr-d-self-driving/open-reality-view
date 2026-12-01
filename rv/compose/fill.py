"""Screen-space hole filling and contact shadows for the rendered world view.

push_pull: pyramid (push-pull) interpolation. Holes take the colour of the nearest surrounding surfaces at every
scale, so a patch of never-observed road under a car continues the road around it instead of a flat grey fallback.
contact_shadows: soft darkening of the ground under every vehicle box (ambient-occlusion style), the dark contact
zone real cars always have; the map itself carves the baked shadows of moving cars away.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def push_pull(rgb: torch.Tensor, w: torch.Tensor, levels: int = 9) -> torch.Tensor:
    """rgb H x W x 3, w H x W in [0, 1] (confidence) -> H x W x 3 with every pixel filled."""
    x = (rgb * w[..., None]).permute(2, 0, 1)[None]
    a = w[None, None]
    pyr = []
    for _ in range(levels):  # push: weighted averages down to coarse levels
        pyr.append((x, a))
        if min(x.shape[-2:]) < 4:
            break
        x = F.avg_pool2d(x, 2, ceil_mode=True)
        a = F.avg_pool2d(a, 2, ceil_mode=True)
    col = x / a.clamp(min=1e-6)
    for x_l, a_l in reversed(pyr[:-1]):  # pull: fill each level's gaps from the level below
        up = F.interpolate(col, size=x_l.shape[-2:], mode="bilinear", align_corners=False)
        c_l = x_l / a_l.clamp(min=1e-6)
        k = a_l.clamp(0, 1)
        col = c_l * k + up * (1 - k)
    return col[0].permute(1, 2, 0)


def ground_fill(rgb: torch.Tensor, alpha: torch.Tensor, depth: torch.Tensor, K: torch.Tensor, T_wc: torch.Tensor,
                ground_z: float, fallback: torch.Tensor, fade_m: float = 70.0,
                far: torch.Tensor | None = None, fringe_px: int = 0, haze_m: float = 0.0) -> torch.Tensor:
    """Fill below-horizon holes of the render from the surrounding ROAD only (pixels whose surface lies within 25 cm
    of the ground plane), so a never-observed patch continues the asphalt / lane colours around it. Holes above the
    horizon are left to the sky. Returns the composited H x W x 3 image.

    far (W34): far-field image (distant scenery / horizon haze per direction). A hole whose ground point lies far
    behind the road around it (the gap above a roof, between buildings) is not road: something occludes that ground,
    so it shows the far field instead of asphalt."""
    H, W = alpha.shape
    dev = alpha.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
    rw = ray @ T_wc[:3, :3].T
    below = rw[..., 2] < 0
    z = T_wc[2, 3] + rw[..., 2] * torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
    road = torch.isfinite(depth) & ((z - ground_z).abs() < 0.25)
    if fringe_px > 0:  # dark fringes of mover holes (car underside / shadow leftovers): outliers -> refilled (W38)
        hole = (alpha < 0.5).float()[None, None]
        near_hole = F.max_pool2d(hole, 2 * fringe_px + 1, 1, fringe_px)[0, 0] > 0
        lum = rgb.mean(-1)
        rw_ = (alpha * road.float())[None, None]
        loc = F.avg_pool2d((lum * alpha * road.float())[None, None], 31, 1, 15, count_include_pad=False)
        loc = (loc / F.avg_pool2d(rw_, 31, 1, 15, count_include_pad=False).clamp(min=1e-3))[0, 0]
        dark = road & near_hole & (lum < loc * 0.7)
        alpha = torch.where(dark, torch.zeros_like(alpha), alpha)
        road = road & ~dark
    w = alpha * road.float()
    if float(w.sum()) < 100:
        return rgb * alpha[..., None] + fallback * (1 - alpha[..., None])
    road_fill = push_pull(rgb, w)
    any_fill = push_pull(rgb, alpha * torch.isfinite(depth).float())
    # small holes (gaps in walls behind pedestrians, poles): continue whatever surrounds them; large ones: road only
    near_surface = F.max_pool2d((alpha > 0.5).float()[None, None], 41, 1, 20)[0, 0] > 0
    small = F.avg_pool2d((alpha > 0.5).float()[None, None], 41, 1, 20, count_include_pad=False)[0, 0] > 0.35
    filled = torch.where((near_surface & small)[..., None], any_fill, road_fill)
    # beyond the mapped range the ground fades into the old background (distance haze), not a grey wall
    cam_h = (T_wc[2, 3] - ground_z).clamp(min=0.5)
    dist = cam_h / (-rw[..., 2] / rw.norm(dim=-1)).clamp(min=1e-3)
    k = ((fade_m - dist) / 30.0).clamp(0, 1)[..., None]
    if haze_m > 0:  # r15: the road thins out into the haze with distance (no flat pale band where the map ends)
        k = torch.exp(-(dist - (fade_m - 30.0)).clamp(min=0) / haze_m)[..., None]
    k = torch.maximum(k, (near_surface & small)[..., None].float())  # small gaps keep their surroundings at any range
    if far is not None:
        t_g = cam_h / (-rw[..., 2]).clamp(min=1e-4)  # camera-z depth of the ground plane along each ray
        d_road = push_pull(torch.where(road, depth, torch.zeros_like(depth))[..., None].expand(-1, -1, 3).contiguous(),
                           w)[..., 0]
        behind = ((t_g - (d_road * 1.3 + 3.0)) / (d_road * 0.3 + 3.0)).clamp(0, 1)[..., None]  # soft
        behind = behind * (~(near_surface & small))[..., None].float()  # small gaps keep their surroundings
        behind = F.avg_pool2d(behind.permute(2, 0, 1)[None], 15, 1, 7, count_include_pad=False)[0].permute(1, 2, 0)
        filled = filled * (1 - behind) + far * behind
        k = torch.maximum(k, behind)
        fallback = torch.where(below[..., None], far, fallback)
    bg = torch.where(below[..., None], filled * k + fallback * (1 - k), fallback)
    return rgb * alpha[..., None] + bg * (1 - alpha[..., None])


def contact_shadows(depth: torch.Tensor, K: torch.Tensor, T_wc: torch.Tensor, ground_z: float, boxes: dict | None,
                    strength: float = 0.55, soft_m: float = 0.6) -> torch.Tensor:
    """Multiplier H x W (1 = unshadowed) for ground pixels under vehicle boxes. depth: H x W (inf = none, then the
    ground plane is used); boxes: dict c (B,3), R (B,3,3 box->world), half (B,3)."""
    H, W = depth.shape
    dev = depth.device
    out = torch.ones(H, W, device=dev)
    if boxes is None or len(boxes["c"]) == 0:
        return out
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
    rw = ray @ T_wc[:3, :3].T
    o = T_wc[:3, 3]
    t_g = (ground_z - o[2]) / rw[..., 2].clamp(max=-1e-4)  # depth (z) to the ground plane (cam z = ray z = 1)
    d = torch.where(torch.isfinite(depth), depth, torch.where(rw[..., 2] < 0, t_g, torch.full_like(t_g, 1e9)))
    p = o + rw * d[..., None]
    near_ground = (p[..., 2] - ground_z).abs() < 1.0
    sel = torch.nonzero(near_ground.reshape(-1)).squeeze(1)
    if sel.numel() == 0:
        return out
    q = p.reshape(-1, 3)[sel]
    occ = torch.zeros(q.shape[0], device=dev)
    for c, R, half in zip(boxes["c"], boxes["R"], boxes["half"]):
        loc = (q - c) @ R  # box frame
        # signed distance outside the (slightly shrunk) footprint; inside -> full contact shadow
        dx = (loc[:, 0].abs() - half[0] * 0.95).clamp(min=0)
        dy = (loc[:, 1].abs() - half[1] * 0.9).clamp(min=0)
        dist = torch.sqrt(dx * dx + dy * dy)
        on_ground = ((loc[:, 2] + half[2]).abs() < 0.3).float()  # within 30 cm of this box's bottom
        inner = torch.exp(-((loc[:, 0] / (half[0] + 0.3)) ** 2 + (loc[:, 1] / (half[1] + 0.2)) ** 2))  # darkest centre
        s = torch.exp(-(dist / soft_m) ** 2) * (0.6 + 0.4 * inner) * on_ground
        occ = torch.maximum(occ, s)
    out.view(-1)[sel] = 1 - strength * occ
    return out
