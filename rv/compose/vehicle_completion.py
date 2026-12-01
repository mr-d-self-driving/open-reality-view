"""360-degree vehicle completion: a car-body template per vehicle box, only where the car was never observed.

Cars next to / behind the ego car are usually seen from one side or from above only, so the map holds a partial
shell that renders as a blob from the chase camera. Here every car-like box (parked or moving) gets a body template
(the procedural car shape, scaled to the box), tinted with the car's observed paint colour, and only the template
points with no observed Gaussian nearby are added ("predicted" part, kept separate from real observations, which
always win). Later the generator (AVM-style) replaces the template colours with generated appearance.
"""

from __future__ import annotations

import numpy as np
import torch


from rv.splat.stream_map import Gaussians

CAR_LIKE = {"REGULAR_VEHICLE", "LARGE_VEHICLE"}
_TEMPLATE: dict = {}


def _unit_template(dev: torch.device, voxel: float = 0.03):
    """Car surface in a unit box frame (centre 0, half extents 1) + shading per point: paint ~1 (lit from above),
    glass / trim / tyres dark, rims grey, lights. Built from the detailed crossover body (ego_car_pbr)."""
    key = (str(dev), voxel)
    if key not in _TEMPLATE:
        from rv.compose import ego_car_pbr as pb

        car = pb.build(voxel=voxel)
        keep = car["mat"] != pb.SHADOW
        xyz, n, mat = car["xyz"][keep], car["n"][keep], car["mat"][keep]
        lo = np.array([xyz[:, 0].min(), xyz[:, 1].min(), 0.0])
        hi = np.array([xyz[:, 0].max(), xyz[:, 1].max(), xyz[:, 2].max()])
        unit = ((xyz - (lo + hi) / 2) / ((hi - lo) / 2)).astype(np.float32)
        lit = (0.72 + 0.28 * n[:, 2:3]).astype(np.float32)  # sky light from above
        f = {pb.PAINT: 1.0, pb.GLASS: 0.16, pb.TRIM: 0.12, pb.TYRE: 0.08, pb.RIM: 0.55, pb.TAIL: 0.5, pb.HEAD: 1.3}
        shade = np.array([f[int(m)] for m in mat], np.float32)[:, None] * lit
        roof = (mat == pb.GLASS) & (n[:, 2] > 0.85)  # the template's glass roof panel (most cars have a painted roof)
        _TEMPLATE[key] = (torch.from_numpy(unit).to(dev), torch.from_numpy(np.clip(shade, 0.05, 1.3)).to(dev),
                          torch.from_numpy(roof).to(dev), torch.from_numpy(lit).to(dev))
    return _TEMPLATE[key]


def _box_template(dev: torch.device, n: int = 200):
    """W68: long vehicles (buses, trucks): a rounded box surface in the unit frame (sides, roof, ends, no floor),
    dark lower band (wheels / underbody) and a dark window band on the sides; paint elsewhere."""
    key = ("box", str(dev), n)
    if key not in _TEMPLATE:
        g = torch.linspace(-1, 1, n, device=dev)
        a, b = torch.meshgrid(g, g, indexing="ij")
        faces = []
        for axis in range(3):
            for sgn in (-1.0, 1.0):
                if axis == 2 and sgn < 0:
                    continue  # no floor
                cols = [a, b]
                pt = [None, None, None]
                others = [k for k in range(3) if k != axis]
                pt[axis] = torch.full_like(a, sgn)
                pt[others[0]], pt[others[1]] = cols
                faces.append(torch.stack(pt, -1).reshape(-1, 3))
        unit = torch.cat(faces)
        z = unit[:, 2]
        side = unit[:, 1].abs() > 0.999
        shade = torch.full((unit.shape[0], 1), 0.95, device=dev)
        shade[z < -0.55] = 0.12  # wheels / underbody
        shade[side & (z > 0.05) & (z < 0.6)] = 0.22  # window band
        shade[unit[:, 2] > 0.999] = 1.05  # roof, lit from above
        _TEMPLATE[key] = (unit, shade)
    return _TEMPLATE[key]


class VehicleCompletion:
    def __init__(self, device: torch.device, observed_m: float = 0.08):
        self.dev, self.obs_m = device, observed_m
        self.underlay = False
        self.true_colours = False  # r17: underlay takes the colour of the real points next to it (blocky: rejected)
        self.paint_roof = False  # r18
        self.long_moving = False  # r22: MOVING vans / trucks / buses get a plain body just inside their box (no see-through)
        self.long_body = False
        # W74 stand-in: a MOVING car is drawn as one clean body (template at box size, one steady paint colour per
        # track) and its scanned points are not drawn at all. The scanned shell of a moving car is rebuilt from the
        # last fraction of a second of noisy points every frame: fuzzy outline, different shape each frame (flicker).
        self.standin, self.standin_speed = False, 1.0
        self.live_texture = False
        self._si_tracks: set = set()
        self._si_col: dict = {}
        self.si_boxes = None  # (c, R, half, v) of the stand-in cars at t_ref, for the renderer to drop their points
        self.parts = Gaussians(torch.zeros(0, 3, device=device), torch.zeros(0, 3, device=device), torch.zeros(0, device=device))
        self.vel = torch.zeros(0, 3, device=device)
        self.t_ref = 0.0

    @torch.no_grad()
    def update(self, boxes, observed: Gaussians, t_ref: float, views: dict | None = None) -> None:
        """boxes: dict with c (B,3), R (B,3,3 box->world), half (B,3), v (B,3) world, at t_ref; observed: all map
        Gaussians (static + objects at t_ref)."""
        dev = self.dev
        if boxes is None or len(boxes["c"]) == 0:
            self.parts = Gaussians(torch.zeros(0, 3, device=dev), torch.zeros(0, 3, device=dev), torch.zeros(0, device=dev))
            self.vel = torch.zeros(0, 3, device=dev)
            return
        unit, shade, roof_m, lit_m = _unit_template(dev)
        if self.paint_roof:  # r18: painted roof instead of the template's black glass roof
            shade = torch.where(roof_m[:, None], lit_m, shade)
        out_xyz, out_rgb, out_v, out_r = [], [], [], []
        si = []
        uu = boxes.get("uuid") or [None] * len(boxes["c"])
        # coarse 2D grid over the map points, sorted once: each box only tests the points of the cells it covers
        # (W33: was every map point x every box, 2.2 s per update)
        G = 4.0
        p_all = observed.xyz
        gx = torch.floor(p_all[:, 0] / G).long()
        gy = torch.floor(p_all[:, 1] / G).long()
        gx0, gy0 = int(gx.min()) if len(gx) else 0, int(gy.min()) if len(gy) else 0
        W_ = (int(gy.max()) - gy0 + 3) if len(gy) else 1
        gkey = (gx - gx0) * W_ + (gy - gy0)
        gkey, order = torch.sort(gkey)
        for bi, (c, R, half, v) in enumerate(zip(boxes["c"], boxes["R"], boxes["half"], boxes["v"])):
            uid = uu[bi] if bi < len(uu) else None
            rad = float((half[:2] * 1.15 + 0.1).norm())
            cx, cy = float(c[0]), float(c[1])
            ix0, ix1 = int(np.floor((cx - rad) / G)) - gx0, int(np.floor((cx + rad) / G)) - gx0
            iy0, iy1 = int(np.floor((cy - rad) / G)) - gy0, int(np.floor((cy + rad) / G)) - gy0
            iy0, iy1 = max(iy0, 0), min(iy1, W_ - 1)  # keep keys inside the grid (no aliasing into other columns)
            idx = []
            for ix in range(ix0, ix1 + 1) if iy1 >= iy0 else ():
                lo = torch.searchsorted(gkey, torch.tensor(ix * W_ + iy0, device=dev))
                hi = torch.searchsorted(gkey, torch.tensor(ix * W_ + iy1, device=dev), right=True)
                if int(hi) > int(lo):
                    idx.append(order[int(lo):int(hi)])
            sel = torch.cat(idx) if idx else torch.zeros(0, dtype=torch.long, device=dev)
            p = p_all[sel]
            # observed Gaussians inside the (slightly padded) box, in box-normalised coordinates
            loc = (p - c) @ R
            inside_l = (loc.abs() <= half * 1.15 + 0.1).all(1)
            inside = sel[inside_l]
            q = loc[inside_l]
            long_v = float(half[0]) > 3.25
            long_mv = long_v and self.long_moving and float(v.norm()) > 1.0  # r22
            if long_v and not (self.long_body or long_mv):  # long vehicle: a scaled crossover looks wrong
                continue
            if long_v:
                # W70: vans / buses / trucks: plain painted body well INSIDE the box (10 %), so every real point lies
                # in front of it and only the gaps between sparse scans (and the never-seen roof) show the paint.
                # (W68 drew it at full box size with window bands: it hid the real bus behind a brown box.)
                u_b, s_b = _box_template(dev)
                tpl = u_b * half * torch.tensor([0.97, 0.9, 0.9], device=dev)
                shade_v = torch.where(u_b[:, 2:3] < -0.6, torch.full_like(s_b, 0.15), torch.ones_like(s_b))
            else:
                tpl, shade_v = unit * half, shade  # template surface in box coordinates (metres)
            if q.shape[0] >= 30:
                cell = self.obs_m
                key = lambda x: ((torch.floor(x / cell).long() + 512) * torch.tensor([1 << 20, 1 << 10, 1], device=dev)).sum(1)  # noqa: E731
                ks, inv_ = torch.unique(key(q), return_inverse=True)
                paint = observed.rgb[inside]
                c_sum = torch.zeros(ks.numel(), 3, device=dev).index_add_(0, inv_, paint)
                c_cnt = torch.zeros(ks.numel(), device=dev).index_add_(0, inv_, torch.ones_like(inv_, dtype=torch.float32))
                l_sum, l_cnt = torch.zeros(tpl.shape[0], 3, device=dev), torch.zeros(tpl.shape[0], device=dev)
                # a template point counts as observed if any of its 27 neighbour cells holds an observation
                seen = torch.zeros(tpl.shape[0], dtype=torch.bool, device=dev)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            kt = key(tpl + torch.tensor([dx, dy, dz], device=dev) * cell)
                            pos = torch.searchsorted(ks, kt).clamp(max=ks.numel() - 1)
                            hit = ks[pos] == kt
                            seen |= hit
                            l_sum += c_sum[pos] * hit[:, None]
                            l_cnt += c_cnt[pos] * hit
                local = l_sum / l_cnt.clamp(min=1)[:, None]
                # paint colour: median of the brighter half (skip windows / shadows)
                lum = paint.mean(1)
                body = paint[lum >= lum.median()] if paint.shape[0] > 10 else paint
                col = body.median(0).values
            else:
                seen = torch.zeros(tpl.shape[0], dtype=torch.bool, device=dev)
                col = torch.tensor([0.45, 0.45, 0.47], device=dev)
                local = torch.zeros(tpl.shape[0], 3, device=dev)
            standin = False
            if self.standin and (not long_v or self.long_body) and uid is not None:
                if float(v.norm()) > self.standin_speed:
                    self._si_tracks.add(uid)
                standin = uid in self._si_tracks
            if long_v and not standin and not long_mv:  # parked long vehicles keep their scanned points only (a box body hid them)
                continue
            if standin:
                if q.shape[0] >= 30:
                    prev = self._si_col.get(uid)
                    self._si_col[uid] = col if prev is None else prev * 0.92 + col * 0.08
                col = self._si_col.get(uid, col)
                si.append((c, R, half, v))
                pw_t = tpl @ R.T + c
                rgb_t = (shade_v * col).clamp(0, 1)
                if self.live_texture and views is not None and "rgb" in views and "t_cam" in views:
                    rgb_t = self._live_colours(pw_t, v, rgb_t, views, t_ref)
                out_xyz.append(pw_t)
                out_rgb.append(rgb_t)
                out_v.append(v.expand(tpl.shape[0], 3))
                out_r.append(torch.full((tpl.shape[0],), 0.03, device=dev))
                continue
            if self.underlay:
                # W67: the solid body is always there; where observed it sits a few cm inside the observed shell
                # (real points win the depth test), so gaps between sparse LiDAR-pixel points show the car's paint,
                # not the road through the car (see-through shells)
                shrink = torch.where(seen[:, None] & (not long_v), 1.0 - 0.06 / half.clamp(min=0.3), torch.ones_like(tpl))
                keep = torch.ones_like(seen)
                tq = tpl * shrink
            else:
                keep = ~seen
                tq = tpl
            out_xyz.append(tq[keep] @ R.T + c)
            rgb_k = (shade_v * col).clamp(0, 1)
            if self.true_colours and self.underlay and not long_v:
                rgb_k = torch.where(seen[:, None], local, rgb_k)  # gaps between real points show the colour around them
            out_rgb.append(rgb_k[keep])
            out_v.append(v.expand(int(keep.sum()), 3))
            out_r.append(torch.full((int(keep.sum()),), 0.06 if float(half[0]) > 3.25 else 0.03, device=dev))
        self.si_boxes = tuple(torch.stack(x) for x in zip(*si)) if si else None
        if not out_xyz:
            self.parts = Gaussians(torch.zeros(0, 3, device=dev), torch.zeros(0, 3, device=dev), torch.zeros(0, device=dev))
            self.vel = torch.zeros(0, 3, device=dev)
            self.t_ref = t_ref
            return
        xyz = torch.cat(out_xyz)
        self.parts = Gaussians(xyz, torch.cat(out_rgb), torch.cat(out_r))
        self.vel = torch.cat(out_v)
        self.t_ref = t_ref

    def _live_colours(self, pw, v, base, views, t_ref):
        """W74: the clean body is the SHAPE; its colours are the live camera pixels projected onto it (real appearance,
        steady because it is video). A body point takes the camera in which it is seen best: in the image, in front
        of the camera, and the camera's own depth there is at the body (not something in front of it, not the road
        behind it). Points no camera sees keep the paint colour."""
        D, T_cw, K, RGB, tc = views["D"], views["T_cw"], views["K"], views["rgb"], views["t_cam"]
        best = torch.zeros(pw.shape[0], device=pw.device)
        out = base.clone()
        for i in range(D.shape[0]):
            p = pw + v * float(tc[i] - t_ref)
            q = p @ T_cw[i, :3, :3].T + T_cw[i, :3, 3]
            z = q[:, 2]
            u = K[i, 0, 0] * q[:, 0] / z.clamp(min=1e-3) + K[i, 0, 2]
            w_ = K[i, 1, 1] * q[:, 1] / z.clamp(min=1e-3) + K[i, 1, 2]
            GH, GW = D.shape[1:]
            ok = (z > 0.5) & (u >= 1) & (w_ >= 1) & (u < GW - 1) & (w_ < GH - 1)
            ui, vi = u.long().clamp(0, GW - 1), w_.long().clamp(0, GH - 1)
            d = D[i, vi, ui]
            ok &= (d > 0) & ((d - z).abs() < 0.6 + 0.03 * z)
            cu = (1 - ((u / GW) * 2 - 1).abs()).clamp(0, 1)
            cv = (1 - ((w_ / GH) * 2 - 1).abs()).clamp(0, 1)
            wgt = torch.where(ok, cu * cv / z.clamp(min=1.0), torch.zeros_like(z))
            take = wgt > best
            out[take] = RGB[i, vi[take], ui[take]]
            best = torch.where(take, wgt, best)
        return out

    def gather(self, t: float) -> Gaussians:
        """Predicted parts at time t (moving cars advance with their velocity)."""
        g = self.parts
        return Gaussians(g.xyz + self.vel * (t - self.t_ref), g.rgb, g.radius)
