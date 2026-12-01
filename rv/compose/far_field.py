"""Live far field (W65): everything beyond the 3D map comes straight from the current camera images.

The map ends where LiDAR / depth end (~100-200 m); past that the view showed a grey haze. But the cameras do see the
distant buildings, trees and hills. Every view ray of the virtual camera that has no map geometry is extended to a far
point (ground plane hit if it is closer than `far_m`, else `far_m` along the ray), projected into every real camera of
this tick, and coloured by a centrality-weighted blend of the cameras that see it (soft weights: no seams where one
camera hands over to the next). At these distances the virtual camera's offset from the real cameras is small
against the depth, so the parallax error is a fraction of a pixel. Causal: current frames only.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def live_far_field(fs, K: torch.Tensor, T_wc: np.ndarray, H: int, W: int, ground_z: float, far_m: float = 300.0,
                   gains: dict | None = None, stride: int = 2, depth: torch.Tensor | None = None,
                   wall_max_px: int = 400, mov: torch.Tensor | None = None, mov_stride: int = 2, occl_fn=None,
                   views: dict | None = None, view_stride: int = 2, max_range: float = 200.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (colour H x W x 3, weight H x W in [0, 1], far-point distance H x W).

    depth (W68, rendered map depth, inf = no geometry): an empty pixel above map geometry is a wall (or what stands
    behind it) continuing upward, not something 300 m away. It is projected at the horizontal range of the nearest
    geometry below it in the same column (vertical-wall assumption). At 300 m, the 30-60 m buildings above the
    LiDAR's field of view were smeared sideways by the virtual camera's parallax (stretched facades)."""
    dev = K.device
    Tw = torch.tensor(T_wc, dtype=torch.float64, device=dev)
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    ray = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)
    rw = F.normalize(ray @ Tw[:3, :3].float().T, dim=-1)
    eye = Tw[:3, 3]
    t_ground = (ground_z - float(eye[2])) / rw[..., 2].clamp(max=-1e-4)
    dist = torch.where(rw[..., 2] < -1e-4, torch.minimum(t_ground, torch.full_like(t_ground, far_m)),
                       torch.full_like(t_ground, far_m))
    if depth is not None:
        geo = torch.isfinite(depth)
        rxy = rw[..., :2].norm(dim=-1).clamp(min=1e-3)
        # horizontal range of each geometry pixel from the virtual camera
        rng = torch.where(geo, depth * (ray.norm(dim=-1)) * rxy, torch.full_like(depth, -1.0))
        # nearest geometry BELOW in the same column: scan from the bottom up (row index of the last valid pixel)
        rows = torch.arange(H, device=dev)[:, None].expand(H, W)
        idx = torch.where(geo, rows, torch.full_like(rows, -1)).flip(0)
        idx = torch.cummax(torch.where(idx >= 0, H - 1 - idx, torch.full_like(idx, -1)), 0).values.flip(0)
        # cummax on flipped (bottom-first) order: for row r, the largest bottom-first index seen = nearest valid below
        has = (idx >= 0)
        src = torch.where(has, H - 1 - idx, torch.zeros_like(idx))  # back to original row numbers
        r_below = torch.gather(rng, 0, src)
        gap = (src - rows).abs()
        wall = (~geo) & has & (r_below > 3.0) & (gap <= wall_max_px)
        d_wall = (r_below / rxy).clamp(max=far_m)
        dist = torch.where(wall, torch.minimum(dist, d_wall), dist)
    acc = torch.zeros(H, W, 3, device=dev)
    masked = torch.zeros(H, W, dtype=torch.bool, device=dev)
    wsum = torch.zeros(H, W, device=dev)
    dist_out = dist.clone()
    if mov is not None:  # W70: moving objects in the cameras are never painted flat onto the far ground
        mov = F.max_pool2d(mov.float()[:, None], 9, 1, 4)[:, 0] > 0
    for ci_, (c, img) in enumerate(fs.images.items()):
        im = torch.from_numpy(np.ascontiguousarray(img[::stride, ::stride])).to(dev).float() / 255
        if gains is not None and c in gains:
            im = (im * gains[c]).clamp(0, 1)
        h, w = im.shape[:2]
        Kc = torch.tensor(fs.K[c], dtype=torch.float32, device=dev).clone()
        Kc[:2] /= stride
        T_cw = torch.tensor(np.linalg.inv(fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c]), dtype=torch.float64, device=dev)
        # far point relative to this camera: (eye - cam) + dist * rw, in float32 after the float64 offset
        off = (T_cw[:3, :3] @ eye + T_cw[:3, 3]).float()
        pc = (rw * dist[..., None]) @ T_cw[:3, :3].float().T + off
        z = pc[..., 2]
        u = Kc[0, 0] * pc[..., 0] / z.clamp(min=1e-3) + Kc[0, 2]
        v = Kc[1, 1] * pc[..., 1] / z.clamp(min=1e-3) + Kc[1, 2]
        ok = (z > 1.0) & (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2)
        # centrality weight: 1 at the image centre, 0 at the border (smooth hand-over between cameras)
        cu = (1 - ((u / w) * 2 - 1).abs()).clamp(0, 1)
        cv = (1 - ((v / h) * 2 - 1).abs()).clamp(0, 1)
        wgt = torch.where(ok, (cu * cv) ** 2, torch.zeros_like(cu))
        if mov is not None and ci_ < mov.shape[0]:
            mi = (v * stride / mov_stride).long().clamp(0, mov.shape[1] - 1)
            mj = (u * stride / mov_stride).long().clamp(0, mov.shape[2] - 1)
            wgt = torch.where(mov[ci_][mi, mj], torch.zeros_like(wgt), wgt)
        if views is not None and ci_ < views["D"].shape[0]:
            # W72: only what the camera is KNOWN to show at the sample's distance. The camera's own depth at that
            # pixel must agree with the sample (ground point), or be empty for samples beyond the depth range (sky,
            # far scenery). A near thing (building top, car, tree) is never painted flat onto the ground behind it
            # or at 300 m: it is in the map at its real place, or it is left out.
            Dv = views["D"][ci_]

            def look(u_, v_):
                gi_ = (v_ * stride / view_stride).long().clamp(0, Dv.shape[0] - 1)
                gj_ = (u_ * stride / view_stride).long().clamp(0, Dv.shape[1] - 1)
                return Dv[gi_, gj_]

            dv = look(u, v)
            # the sample (ground point / far shell) is hidden in this camera by something nearer with a measured
            # depth (a building's upper floors above the LiDAR's reach, a wall): slide the sample along the view ray
            # until it lies ON the surface the camera measured, so that surface is painted at its real distance
            # (painted on the ground behind it or at 300 m it slid sideways / doubled as the camera moved)
            first = (dv > 0) & ((dv - z).abs() < 0.2 * z + 0.5) | ((dv <= 0) & (z > max_range * 0.9))
            near_s = ok & ~first & (dv > 0) & (dv < max_range)
            d_c = dist
            if bool(near_s.any()):
                d_c = dist.clone()
                for _ in range(5):
                    pc2 = (rw * d_c[..., None]) @ T_cw[:3, :3].float().T + off
                    z2 = pc2[..., 2]
                    u2 = Kc[0, 0] * pc2[..., 0] / z2.clamp(min=1e-3) + Kc[0, 2]
                    v2 = Kc[1, 1] * pc2[..., 1] / z2.clamp(min=1e-3) + Kc[1, 2]
                    in2 = (z2 > 1.0) & (u2 > 1) & (v2 > 1) & (u2 < w - 2) & (v2 < h - 2)
                    dv2 = look(u2, v2)
                    good = near_s & in2 & (dv2 > 0) & ((dv2 - z2).abs() < 0.05 * z2 + 0.3)
                    step = near_s & in2 & (dv2 > 0) & ~good
                    d_c = torch.where(step, torch.minimum((d_c + (dv2 - z2)).clamp(min=2.0), dist), d_c)
                u, v, z = torch.where(good, u2, u), torch.where(good, v2, v), torch.where(good, z2, z)
                dv = torch.where(good, dv2, dv)
                d_c = torch.where(good, d_c, dist)
                cu = (1 - ((u / w) * 2 - 1).abs()).clamp(0, 1)
                cv = (1 - ((v / h) * 2 - 1).abs()).clamp(0, 1)
                wgt = torch.where(ok, (cu * cv) ** 2, torch.zeros_like(cu))
            agree = (dv > 0) & ((dv - z).abs() < 0.2 * z + 0.5)
            beyond_ = (dv <= 0) & (z > max_range * 0.9)
            if "sky" in views:  # a far GROUND sample that lands on sky in the camera: the road does not continue flat
                sk = views["sky"][ci_]  # there (a crest, a dip); painting it gave a white band along the horizon
                on_sky = sk[(v * stride / view_stride).long().clamp(0, sk.shape[0] - 1),
                            (u * stride / view_stride).long().clamp(0, sk.shape[1] - 1)]
                beyond_ = beyond_ & ~(on_sky & (dist < far_m - 1e-3))
            okv = agree | beyond_
            if occl_fn is None:
                masked |= (wgt > 0) & ~okv
            wgt = torch.where(okv, wgt, torch.zeros_like(wgt))
            dist_out = torch.where((wgt > 0) & (wsum <= 0), d_c, dist_out)
        if occl_fn is not None:  # W70: camera pixels that show a moving object are never painted flat onto the far
            sel = wgt > 0        # ground (an oncoming car 110 m away became a 40 m dark slab on the road)
            if bool(sel.any()):
                pw_far = (eye.float() + rw * dist[..., None])[sel]
                o_c = torch.tensor((fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c])[:3, 3], dtype=torch.float32, device=dev)
                # ground rays only: above the horizon the far point is 300 m away and the object covers a few pixels
                hit = occl_fn(o_c.expand_as(pw_far), pw_far) & (dist[sel] < far_m - 1e-3)
                wgt[sel] = torch.where(hit, torch.zeros_like(wgt[sel]), wgt[sel])
                masked[sel] |= hit
        grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None]
        col = F.grid_sample(im.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        acc += col * wgt[..., None]
        wsum += wgt
    colour = acc / wsum.clamp(min=1e-6)[..., None]
    if (occl_fn is not None or views is not None) and bool(masked.any()):
        # what a moving object hides from every camera continues its surroundings (road with road, sky with sky)
        from rv.compose.fill import push_pull

        ground = dist < far_m - 1e-3
        for cls in ((ground, ~ground) if views is None else (~ground,)):  # verified mode: only the sky continues
            src, tgt = (wsum > 0) & cls, masked & (wsum <= 0) & cls
            if bool(tgt.any()) and bool(src.any()):
                fill = push_pull(colour, src.float(), levels=9)
                colour = torch.where(tgt[..., None], fill, colour)
                wsum = torch.where(tgt, torch.full_like(wsum, 1.0), wsum)
    return colour, (wsum / 0.05).clamp(0, 1), dist_out
