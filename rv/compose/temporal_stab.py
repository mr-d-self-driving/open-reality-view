"""Motion-aware temporal stabiliser for the final (generated / refined) frame.

A one-step generator run frame by frame re-invents texture every frame (shimmer, popping). Here the previous final
frame is reprojected into the current virtual camera using

  * the rendered depth and both camera poses (static world),
  * the tracked vehicle boxes and their velocities (other cars: X_prev = X - v * dt),
  * the ego-car frame for our own car (rigid with the ego vehicle, so it follows the camera rig, not the world),

and blended in (TAA-style exponential history). A pixel takes history only where the same surface was visible
in the previous frame (depth test after motion), so disocclusions start fresh: no ghost trails. History on moving
objects is additionally clamped to the current neighbourhood colour range. Static, depth-consistent pixels are
not clamped (the clamp would let the generator's per-frame texture changes straight through).

`feedback` (Tesla's "previous output + noise" idea for a one-step fixer): the generator input is pulled towards the
warped previous output, so it starts from content it already produced and only repairs what changed.

Strictly causal: only the previous output is used. All coordinates are camera-relative (no km-scale floats).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _rays(H: int, W: int, K: torch.Tensor) -> torch.Tensor:
    dev = K.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    return torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)


class TemporalStabilizer:
    def __init__(self, alpha: float = 0.8, alpha_mover: float = 0.5, depth_tol: float = 0.04,
                 clamp_gamma: float = 1.25, static_gamma: float = 0.0, feedback: float = 0.0,
                 box_margin: float = 0.4, interp: str = "bicubic", soft_alpha: float = 0.0, soft_gamma: float = 1.0):
        self.alpha, self.alpha_mover, self.tol = alpha, alpha_mover, depth_tol
        # W67: pixels that fail the depth test but are in view (foliage, thin poles, re-scanned car bodies: their
        # rendered depth changes every tick) took fresh generator content every frame = boiling. They now take the
        # previous frame clamped to the current 3x3 colour range (TAA-style): stable, and the clamp stops ghosts
        self.soft_alpha, self.soft_gamma = soft_alpha, soft_gamma
        self.gamma, self.static_gamma, self.feedback, self.margin = clamp_gamma, static_gamma, feedback, box_margin
        self.prev = None
        self._rays = None
        self.interp = interp

    def reset(self) -> None:
        self.prev = None

    @torch.no_grad()
    def warp(self, depth: torch.Tensor, T_wc: torch.Tensor, K: torch.Tensor, t: float,
             T_ego_cam: torch.Tensor | None = None, ego_mask: torch.Tensor | None = None,
             boxes: dict | None = None):
        """depth H x W (inf = sky), T_wc 4x4 float64 (current virtual camera -> world), t seconds,
        T_ego_cam 4x4 float64 (virtual camera in the ego frame), ego_mask H x W bool (own car pixels),
        boxes dict c (B,3) world, R (B,3,3), half (B,3), v (B,3), at time t.
        Returns (history H x W x 3, valid H x W bool, mover H x W bool) or (None, None, None)."""
        self._cur = (depth, T_wc, K, t, T_ego_cam)
        self._cur_ego = ego_mask
        if self.prev is None:
            return None, None, None
        img_p, depth_p, T_wc_p, K_p, t_p, T_ec_p = self.prev
        H, W = depth.shape
        if self._rays is None or self._rays.shape[:2] != (H, W):
            self._rays = _rays(H, W, K)
        ray = self._rays
        geo = torch.isfinite(depth)
        d = torch.where(geo, depth, torch.ones_like(depth))
        pc = ray * d[..., None]  # current camera frame
        # static world: current cam -> previous cam
        T_pc = torch.linalg.inv(T_wc_p) @ T_wc
        R, tr = T_pc[:3, :3].float(), T_pc[:3, 3].float()
        q = pc @ R.T + tr
        q = torch.where(geo[..., None], q, ray @ R.T)  # sky: direction only
        mover = torch.zeros_like(geo)
        dt = float(t - t_p)
        if boxes is not None and len(boxes["c"]) and dt != 0.0:
            o = T_wc[:3, 3]
            Rwc = T_wc[:3, :3].float()
            xr = pc @ Rwc.T  # world offset from the current camera centre
            prev_x = xr.clone()  # each mover pixel's world offset at the previous frame (rigid box motion)
            ws = boxes.get("w", torch.zeros(len(boxes["c"]), device=xr.device))
            for c, Rb, half, v, w in zip(boxes["c"], boxes["R"], boxes["half"], boxes["v"], ws):
                if float(v.norm()) < 0.3 and abs(float(w)) < 0.05:
                    continue  # parked: the static path is exact
                cr = (c.double() - o).float()
                loc = (xr - cr) @ Rb
                inside = geo & (loc.abs() <= half + self.margin).all(-1)
                if not bool(inside.any()):
                    continue
                a = -float(w) * dt  # undo the yaw turned since the previous frame, about the box centre
                ca, sa = torch.cos(torch.tensor(a)), torch.sin(torch.tensor(a))
                Rz = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], device=xr.device)
                c_prev = cr - v.float() * dt
                prev_x[inside] = (xr[inside] - cr) @ Rz.T + c_prev
                mover |= inside
            if mover.any():
                Rcw_p = T_wc_p[:3, :3].T.float()
                op = (o - T_wc_p[:3, 3]).float()  # current minus previous camera centre (float64 difference)
                qm = (prev_x + op) @ Rcw_p.T
                q = torch.where(mover[..., None], qm, q)
        if ego_mask is not None and T_ego_cam is not None and T_ec_p is not None and ego_mask.any():
            T_e = (torch.linalg.inv(T_ec_p) @ T_ego_cam)  # current cam -> previous cam, through the ego frame
            qe = pc @ T_e[:3, :3].float().T + T_e[:3, 3].float()
            q = torch.where(ego_mask[..., None], qe, q)
        z = q[..., 2]
        u = K_p[0, 0] * q[..., 0] / z.clamp(min=1e-3) + K_p[0, 2]
        v = K_p[1, 1] * q[..., 1] / z.clamp(min=1e-3) + K_p[1, 2]
        inb = (z > 1e-3) & (u >= 0.5) & (v >= 0.5) & (u <= W - 0.5) & (v <= H - 0.5)
        grid = torch.stack([u / W * 2 - 1, v / H * 2 - 1], -1)[None]  # pixel centres at +0.5
        x_p = img_p.permute(2, 0, 1)[None]
        hist = F.grid_sample(x_p, grid, mode=self.interp, align_corners=False, padding_mode="border")
        if self.interp == "bicubic":  # anti-ringing: cubic overshoot would accumulate into speckle over the history
            lo = F.grid_sample(-F.max_pool2d(-x_p, 3, 1, 1), grid, mode="bilinear", align_corners=False, padding_mode="border")
            hi = F.grid_sample(F.max_pool2d(x_p, 3, 1, 1), grid, mode="bilinear", align_corners=False, padding_mode="border")
            hist = torch.minimum(torch.maximum(hist, lo), hi)
        hist = hist[0].permute(1, 2, 0).clamp(0, 1)
        dp = torch.where(torch.isfinite(depth_p), depth_p, torch.full_like(depth_p, 1e9))
        # min-depth over a 3x3 footprint: a silhouette edge in either frame must not pass the test by luck
        dp_lo = -F.max_pool2d(-dp[None, None], 3, 1, 1)
        dp_hi = F.max_pool2d(dp[None, None], 3, 1, 1)
        s_lo = F.grid_sample(dp_lo, grid, mode="nearest", align_corners=False)[0, 0]
        s_hi = F.grid_sample(dp_hi, grid, mode="nearest", align_corners=False)[0, 0]
        tol = self.tol * z + 0.05
        ok_geo = geo & (s_hi < 1e8) & ((s_lo - z).abs() <= tol) & ((s_hi - z).abs() <= tol * 2)
        ok_sky = ~geo & (s_lo >= 1e8)
        valid = inb & (ok_geo | ok_sky)
        soft = inb & ~valid
        # W53: a pixel that was our own car / its shadow disc last frame (it moves with us) must never feed a world
        # pixel's history: that left a fading copy of the shadow edge per frame = the "waves" behind the car
        prev_mov = getattr(self, "prev_mov", None)
        if prev_mov is not None:  # W66: last frame's mover + ring pixels (diffusion halos round cars) never feed a
            # pixel that is static now: those halos stayed for ~10 frames = ladder trails behind passing cars
            pm = F.grid_sample(prev_mov.float()[None, None], grid, mode="bilinear", align_corners=False)[0, 0] > 0.01
            self._pm = pm
        prev_ego = getattr(self, "prev_ego", None)
        if prev_ego is not None:
            pe = F.grid_sample(prev_ego.float()[None, None], grid, mode="bilinear", align_corners=False)[0, 0] > 0.01
            now_ego = ego_mask if ego_mask is not None else torch.zeros_like(pe)
            valid = valid & ~(pe & ~now_ego)
            soft = soft & ~(pe | now_ego)
        self._soft = soft
        return hist, valid, mover | (ego_mask if ego_mask is not None else torch.zeros_like(mover))

    @torch.no_grad()
    def guide(self, img: torch.Tensor, hist, valid) -> torch.Tensor:
        """Generator input pulled towards the warped previous output (feedback)."""
        if hist is None or self.feedback <= 0:
            return img
        w = (valid.float() * self.feedback)[..., None]
        return img * (1 - w) + hist * w

    @torch.no_grad()
    def blend(self, cur: torch.Tensor, hist, valid, mover) -> torch.Tensor:
        if hist is None:
            return cur
        x = cur.permute(2, 0, 1)[None]
        mu = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        sd = (F.avg_pool2d(x * x, 3, 1, 1, count_include_pad=False) - mu * mu).clamp(min=0).sqrt()
        mu, sd = mu[0].permute(1, 2, 0), sd[0].permute(1, 2, 0)
        hc = torch.minimum(torch.maximum(hist, mu - self.gamma * sd - 0.02), mu + self.gamma * sd + 0.02)
        if self.static_gamma > 0:
            hs = torch.minimum(torch.maximum(hist, mu - self.static_gamma * sd - 0.04), mu + self.static_gamma * sd + 0.04)
        else:
            hs = hist
        h = torch.where(mover[..., None], hc, hs)
        a = torch.where(mover, torch.full_like(cur[..., 0], self.alpha_mover), torch.full_like(cur[..., 0], self.alpha))
        fresh = getattr(self, "fresh", None)
        mov_now = mover.clone()
        if fresh is not None and fresh.shape == a.shape:  # untracked movers + ring around every mover: no history
            a = torch.where(fresh, torch.zeros_like(a), a)
            mov_now |= fresh
            self.fresh = None
        pm = getattr(self, "_pm", None)
        if pm is not None and pm.shape == a.shape:
            a = torch.where(pm & ~mover, torch.zeros_like(a), a)
            self._pm = None
        self._mov_now = mov_now
        w = (valid.float() * a)[..., None]
        out = cur * (1 - w) + h * w
        soft = getattr(self, "_soft", None)
        if self.soft_alpha > 0 and soft is not None and soft.shape == a.shape:
            hsoft = torch.minimum(torch.maximum(hist, mu - self.soft_gamma * sd - 0.015), mu + self.soft_gamma * sd + 0.015)
            ws = (soft & (a > 0)).float() * self.soft_alpha
            if pm is not None:
                ws = ws * (~(pm & ~mover)).float()
            out = torch.where(soft[..., None], cur * (1 - ws[..., None]) + hsoft * ws[..., None], out)
            self._soft = None
        return out

    def push(self, img: torch.Tensor) -> None:
        mv = getattr(self, "_mov_now", None)
        self.prev_mov = None if mv is None else F.max_pool2d(mv.float()[None, None], 9, 1, 4)[0, 0] > 0
        ego = getattr(self, "_cur_ego", None)
        self.prev_ego = None if ego is None else F.max_pool2d(ego.float()[None, None], 5, 1, 2)[0, 0] > 0
        depth, T_wc, K, t, T_ec = self._cur
        self.prev = (img.detach().float(), depth.detach(), T_wc.clone(), K.clone(), t,
                     None if T_ec is None else T_ec.clone())
