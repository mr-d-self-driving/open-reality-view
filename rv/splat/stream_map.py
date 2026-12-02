"""Streaming Gaussian map [C] on the GPU.

Static layer: accumulated in world space, deduplicated on a voxel grid (newest observation wins),
culled by distance from the ego car, age since last observation, and a hard cap.
Object memory: each moving track accumulates Gaussians in its own box frame (canonical space), so sides
seen earlier persist after they leave view; rendered at the track's pose extrapolated by its velocity.
Deformable tracks (pedestrians) keep only very recent observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_BITS = 20
_OFF = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1


@dataclass
class Gaussians:
    xyz: torch.Tensor  # N x 3 world
    rgb: torch.Tensor  # N x 3 in 0..1
    radius: torch.Tensor  # N, metres
    vel: torch.Tensor | None = None  # N x 3 m/s (dynamic only)
    far: torch.Tensor | None = None  # N bool: observed from beyond the memory range (static inserts, W72)
    q: torch.Tensor | None = None  # N view-quality footprint (m) incl. grazing angle; smaller = sharper (static inserts)

    def __len__(self) -> int:
        return int(self.xyz.shape[0])


def _rz(a: torch.Tensor) -> torch.Tensor:
    """Batch of rotations about z by angle a (N) -> N x 3 x 3."""
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], 1).view(-1, 3, 3)


def _cat(a: Gaussians, b: Gaussians) -> Gaussians:
    return Gaussians(torch.cat([a.xyz, b.xyz]), torch.cat([a.rgb, b.rgb]), torch.cat([a.radius, b.radius]))


def _take(g: Gaussians, idx: torch.Tensor) -> Gaussians:
    return Gaussians(g.xyz[idx], g.rgb[idx], g.radius[idx], g.vel[idx] if g.vel is not None else None)


class ObjectMemory:
    def __init__(self, device: torch.device, voxel_m: float = 0.06, keep_s: float = 3.0,
                 keep_deformable_s: float = 0.25, max_tracks: int = 4096):
        self.dev = device
        self.voxel = voxel_m
        self.keep = keep_s
        self.keep_deform = keep_deformable_s
        self.keep_moving = 0.0  # > 0: max point age (s) on moving vehicles (no stacked scans)
        self.keep_moving_min_len = 0.0  # r24: only vehicles at least this long (m): vans, trucks, buses
        self.keep_moving_long, self.keep_moving_long_len = 0.0, 6.5  # r27
        self.len_x = torch.zeros(max_tracks, device=device)
        self.refresh_m = 0.0  # > 0: coarse cell size within which a new observation replaces older object points
        self.ids: dict[str, int] = {}
        T = max_tracks
        self.c = torch.zeros(T, 3, device=device)
        self.R = torch.eye(3, device=device).repeat(T, 1, 1)
        self.v = torch.zeros(T, 3, device=device)
        self.w = torch.zeros(T, device=device)  # yaw rate (turning cars)
        # times are float64: absolute timestamps (~3e8 s) are only resolved to ~32 s in float32
        self.t_ref = torch.zeros(T, dtype=torch.float64, device=device)
        self.last_seen = torch.full((T,), -1e9, dtype=torch.float64, device=device)
        self.deform = torch.zeros(T, dtype=torch.bool, device=device)
        z = torch.zeros(0, 3, device=device)
        self.local, self.rgb, self.radius = z, z.clone(), torch.zeros(0, device=device)
        self.ground_clear_m = 0.0
        self.fuzz_frac = 0.0  # r12 > 0: hide the loose shell of one-off points round scanned cars (see solid_mask)
        self.n_obs = torch.zeros(0, device=device)  # how many times each stored voxel was observed
        self.tid = torch.zeros(0, dtype=torch.long, device=device)
        self.t_seen = torch.zeros(0, dtype=torch.float64, device=device)

    def __len__(self) -> int:
        return int(self.local.shape[0])

    def update(self, boxes, obs, t_now: float) -> None:
        if len(boxes):
            for u in boxes.uuids:
                if u not in self.ids:
                    self.ids[u] = len(self.ids) % self.c.shape[0]
            idx = torch.tensor([self.ids[u] for u in boxes.uuids], device=self.dev)
            # copy-on-write so snapshots handed to the render thread never change underneath it
            self.c, self.R, self.v, self.w = self.c.clone(), self.R.clone(), self.v.clone(), self.w.clone()
            self.t_ref, self.last_seen, self.deform = self.t_ref.clone(), self.last_seen.clone(), self.deform.clone()
            self.c[idx], self.R[idx], self.v[idx] = boxes.c, boxes.R, boxes.v
            self.w[idx] = boxes.w if getattr(boxes, "w", None) is not None else torch.zeros_like(self.w[idx])
            self.t_ref[idx] = boxes.t_ref
            self.last_seen[idx] = t_now
            self.deform[idx] = boxes.deformable
            if getattr(boxes, "half", None) is not None:
                self.len_x = self.len_x.clone()
                self.len_x[idx] = boxes.half[:, 0] * 2
            pw, rgb, rad, b, t_obs = obs
            rad = rad.clamp(min=self.voxel * 0.8)
            if pw.shape[0]:
                tid = idx[b]
                dt = (t_obs.double() - self.t_ref[tid]).float()
                centre = self.c[tid] + self.v[tid] * dt[:, None]
                R_obs = _rz(self.w[tid] * dt) @ self.R[tid]  # box orientation at the observation time
                local = torch.einsum("nji,nj->ni", R_obs, pw - centre)
                if self.ground_clear_m > 0 and getattr(boxes, "half", None) is not None:
                    # W69: the bottom slab of a vehicle box is road (in the car's shadow), not car: stored with the
                    # object it travelled along as a dark rectangle under / behind every moving car
                    okg = (local[:, 2] > -boxes.half[b][:, 2] + self.ground_clear_m) | self.deform[tid]
                    local, rgb, rad, tid, t_obs = local[okg], rgb[okg], rad[okg], tid[okg], t_obs[okg]
                if self.refresh_m > 0 and self.local.shape[0]:
                    # re-observed parts replace their old points (no stacked shells from box-pose jitter =
                    # ghosting); memory is only kept for the sides the cameras cannot see right now
                    def ck(p, t):
                        a = (torch.floor(p / self.refresh_m).long() + (1 << 15)).clamp(0, (1 << 16) - 1)
                        return (t << 48) | (a[:, 0] << 32) | (a[:, 1] << 16) | a[:, 2]
                    ks = torch.unique(ck(local, tid))
                    ko = ck(self.local, self.tid)
                    pos = torch.searchsorted(ks, ko).clamp(max=ks.numel() - 1)
                    stale = (ks[pos] == ko) & (self.t_seen < t_obs.double().min() - 1e-3)
                    if bool(stale.any()):
                        k = torch.nonzero(~stale).squeeze(1)
                        self.local, self.rgb, self.radius, self.tid, self.t_seen = \
                            self.local[k], self.rgb[k], self.radius[k], self.tid[k], self.t_seen[k]
                        self.n_obs = self.n_obs[k]
                local_all = torch.cat([self.local, local])
                tid_all = torch.cat([self.tid, tid])
                t_all = torch.cat([self.t_seen, t_obs.double()])
                ijk = (torch.floor(local_all / self.voxel).long() + (1 << 15)).clamp(0, (1 << 16) - 1)
                key = (tid_all << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]
                order = torch.argsort(key * 2 + torch.cat([torch.zeros_like(self.tid), torch.ones_like(tid)]))
                _, ginv, counts = torch.unique_consecutive(key[order], return_inverse=True, return_counts=True)
                last = order[torch.cumsum(counts, 0) - 1]
                n_all = torch.cat([self.n_obs, torch.ones(local.shape[0], device=self.dev)])  # hits add up per voxel
                self.n_obs = torch.zeros(counts.shape[0], device=self.dev).index_add_(0, ginv, n_all[order])
                self.local, self.tid, self.t_seen = local_all[last], tid_all[last], t_all[last]
                self.rgb = torch.cat([self.rgb, rgb])[last]
                self.radius = torch.cat([self.radius, rad])[last]
        # forget: pedestrians after keep_deform, rigid objects after keep_s without being seen
        age = t_now - self.t_seen
        keep = torch.where(self.deform[self.tid], age < self.keep_deform, age < self.keep)
        if self.keep_moving > 0:  # moving vehicles: old scans carry pose error and stack into "blinds" (W40)
            moving = self.v[self.tid].norm(dim=1) > 1.0
            if self.keep_moving_min_len > 0:
                moving &= self.len_x[self.tid] >= self.keep_moving_min_len
            keep &= ~moving | (age < self.keep_moving)
            if self.keep_moving_long > 0:  # r27: trucks / buses: stacked scans slide along the body (smear)
                big = (self.v[self.tid].norm(dim=1) > 1.0) & (self.len_x[self.tid] >= self.keep_moving_long_len)
                keep &= ~big | (age < self.keep_moving_long)
        keep &= (t_now - self.last_seen[self.tid]) < self.keep
        if not bool(keep.all()):
            k = torch.nonzero(keep).squeeze(1)
            self.local, self.rgb, self.radius, self.tid, self.t_seen = \
                self.local[k], self.rgb[k], self.radius[k], self.tid[k], self.t_seen[k]
            self.n_obs = self.n_obs[k]

    def solid_mask(self, cell: float = 0.05) -> torch.Tensor:
        """r12: scanned cars carry a loose shell of dots outside their surface: one-off flying pixels at the
        silhouette, a new handful every frame, never hit again. The real surface is hit frame after frame. Per
        point: observation hits summed over the 3x3x3 block of 5 cm cells round it; points whose block holds less
        than fuzz_frac of the object's well-observed blocks (90th percentile) are hidden. Relative per object, so a car seen for
        0.3 s and one seen for 10 s are judged alike. Pedestrians and tiny objects are left alone."""
        n = self.local.shape[0]
        ok = torch.ones(n, dtype=torch.bool, device=self.dev)
        if n == 0 or self.fuzz_frac <= 0:
            return ok
        ijk = (torch.floor(self.local / cell).long() + (1 << 15)).clamp(1, (1 << 16) - 2)
        key = (self.tid << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]
        uq, inv = torch.unique(key, return_inverse=True)
        w = torch.zeros(uq.shape[0], device=self.dev).index_add_(0, inv, self.n_obs)
        tot = torch.zeros_like(w)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    kq = uq + ((dx << 32) + (dy << 16) + dz)
                    pos = torch.searchsorted(uq, kq).clamp(max=uq.numel() - 1)
                    tot += torch.where(uq[pos] == kq, w[pos], torch.zeros_like(w))
        tp = tot[inv]
        # block weight of the object's well-observed surface: 90th percentile over its points
        order = torch.argsort(self.tid.double() * 1e7 + tp.double().clamp(max=9e6))
        tids, cnt = torch.unique_consecutive(self.tid[order], return_counts=True)
        mid = torch.cumsum(cnt, 0) - cnt + (cnt * 9) // 10
        med = torch.zeros(self.c.shape[0], device=self.dev)
        med[tids] = tp[order][mid]
        npts = torch.zeros(self.c.shape[0], dtype=torch.long, device=self.dev)
        npts[tids] = cnt
        return (tp >= self.fuzz_frac * med[self.tid]) | self.deform[self.tid] | (npts[self.tid] < 2000)

    def gather(self, t: float) -> Gaussians:
        return _objects_at(t, self.local, self.rgb, self.radius, self.tid, self.c, self.R, self.v, self.t_ref, self.w)

    def completed(self) -> tuple:
        """Object arrays with left-right symmetry completion for rigid tracks: vehicles are mirror-symmetric
        about their centre plane, so the unseen side takes the geometry + photo colours of the seen side.
        Mirrored points are only added where the object memory has no observation of its own."""
        if len(self) == 0:
            return (self.local, self.rgb, self.radius, self.tid)
        if self.fuzz_frac > 0:
            m_ = self.solid_mask()
            loc_, rgb_, rad_, tid_ = self.local[m_], self.rgb[m_], self.radius[m_], self.tid[m_]
            sub = ObjectMemory.__new__(ObjectMemory)
            sub.__dict__.update(self.__dict__)
            sub.local, sub.rgb, sub.radius, sub.tid, sub.fuzz_frac = loc_, rgb_, rad_, tid_, 0.0
            return sub.completed()
        rigid = ~self.deform[self.tid]
        mir = self.local[rigid] * torch.tensor([1.0, -1.0, 1.0], device=self.dev)
        mtid = self.tid[rigid]
        v = 0.08

        def key(p, tid):
            ijk = (torch.floor(p / v).long() + (1 << 15)).clamp(0, (1 << 16) - 1)
            return (tid << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]

        ks = torch.unique(key(self.local, self.tid))
        km = key(mir, mtid)
        pos = torch.searchsorted(ks, km).clamp(max=ks.numel() - 1)
        new = ks[pos] != km
        return (torch.cat([self.local, mir[new]]), torch.cat([self.rgb, self.rgb[rigid][new]]),
                torch.cat([self.radius, self.radius[rigid][new]]), torch.cat([self.tid, mtid[new]]))


def _objects_at(t, local, rgb, radius, tid, c, R, v, t_ref, w=None) -> Gaussians:
    dt = (t - t_ref[tid]).float()
    centre = c[tid] + v[tid] * dt[:, None]
    Rt = R[tid] if w is None else _rz(w[tid] * dt) @ R[tid]  # turning cars keep turning between boxes
    return Gaussians(torch.einsum("nij,nj->ni", Rt, local) + centre, rgb, radius)


@dataclass(frozen=True)
class MapSnapshot:
    """Immutable view of the map for the render thread (tensors are never modified in place)."""

    static: Gaussians
    objects: tuple
    transient: Gaussians

    def gather(self, t: float) -> tuple[Gaussians, int, int]:
        obj = _cat(_objects_at(t, *self.objects), self.transient)
        return _cat(self.static, obj), len(self.static), len(obj)


class StreamingGaussianMap:
    def __init__(self, device: torch.device, voxel_m: float = 0.12, max_static: int = 2_000_000,
                 max_range_m: float = 100.0, max_age_s: float = 30.0, fuse_min_obs: int = 1,
                 min_show: int = 1, symmetry: bool = False, keep: str = "newest", object_voxel_m: float = 0.06,
                 color_fuse: bool = False, min_neighbors: int = 0, neighbor_cell_m: float = 0.25,
                 object_refresh_m: float = 0.0):
        """fuse_min_obs = 1: newest observation wins per voxel (accurate LiDAR-grade depth).
        fuse_min_obs > 1: voxels average all observations and are only shown once that many separate
        updates agreed (rejects single-frame flying pixels from noisy learned depth)."""
        self.dev = device
        # keep="newest": the latest observation wins per voxel. keep="best": the sharpest one (smallest footprint =
        # closest, highest-resolution view) wins, so a surface only gets sharper as the car approaches and never
        # degrades to a far / oblique view as it drives away (stable colours: a persistent world, not re-stitching)
        self.keep = keep
        # color_fuse: a voxel's colour = quality-weighted mean of all near-best observations (several cameras /
        # moments) instead of one observation: no exposure blotches between neighbouring voxels, less shimmer
        self.color_fuse = color_fuse
        self.cw = torch.zeros(0, device=device)  # accumulated colour weight per static Gaussian
        self.min_obs = fuse_min_obs
        # floater filter: hide static Gaussians whose coarse cell (and its 26 neighbours) hold fewer than
        # min_neighbors Gaussians: isolated flying pixels at depth edges, wires and tree fringe in the sky
        self.min_nb, self.nb_cell = min_neighbors, neighbor_cell_m
        self.shadow_free_ground = False
        self.archive = None  # list of archived point chunks when enable_archive() was called
        self.ground_q_floor = 0.0
        self.min_show = min_show  # show a voxel only after this many updates observed it (no one-off streaks)
        self.symmetry = symmetry  # mirror-complete rigid objects (vehicles) for 360-degree shape
        self.voxel = voxel_m
        self.max_static = max_static
        self.max_range = max_range_m
        self.max_age = max_age_s
        empty = torch.zeros(0, 3, device=device)
        self.static = Gaussians(empty, empty.clone(), torch.zeros(0, device=device))
        self.t_seen = torch.zeros(0, dtype=torch.float64, device=device)
        self.n_obs = torch.zeros(0, device=device)
        self.n_ghost = torch.zeros(0, device=device)
        self.q = torch.zeros(0, device=device)  # raw footprint (m) of the kept observation: smaller = sharper view
        self.objects = ObjectMemory(device, voxel_m=object_voxel_m)
        self.objects.refresh_m = object_refresh_m
        self.transient = Gaussians(empty.clone(), empty.clone(), torch.zeros(0, device=device))  # replaced per update
        # W70 persistence: a coarse cell (1 m x 1 m x 0.25 m) becomes permanent only after it stayed occupied for
        # persist_s without a gap; until then its points are shown for the moment they are observed only. A moving
        # thing with no box (cars beyond annotation range, anything unlabelled) leaves each cell within a fraction of
        # a second, so it can never write a trail into the map. Category-free, causal.
        self.persist_s, self.persist_gap = 0.0, 0.35
        self._pk = torch.zeros(0, dtype=torch.long, device=device)
        self._pt0 = torch.zeros(0, dtype=torch.float64, device=device)
        self._pt1 = torch.zeros(0, dtype=torch.float64, device=device)
        self._pconf = torch.zeros(0, dtype=torch.bool, device=device)
        self._t_ins = -1e9
        # W72 level of detail: the voxel a point lives in matches the footprint of the view it came from
        # (voxel * 2^level). With one fixed 2.5 cm voxel, anything seen from > ~15 m almost never hit the same voxel
        # twice, so it was never confirmed (min_show) and never drawn: 70 % of the stored map was invisible, the
        # 40 M cap was full after 3 s and the cap then deleted the oldest CONFIRMED areas (the road and buildings
        # we had passed). Coarse points give way to finer ones of the same surface, never the other way round.
        self.lod, self.lod_max = False, 6
        self.lvl = torch.zeros(0, dtype=torch.long, device=device)
        self.unconfirmed_keep_s = 0.5
        self._n_ins = 0
        # W73 speed: every map operation ran over all stored points every tick (sort, carve, gates: ~1.5 s at 40 M).
        # Points seen from close that are now > freeze_m from the car cannot get better (keep = best) and nothing
        # observes them closely any more: they move to a frozen store that is only rendered. New (far) observations
        # of a frozen cell are dropped at insert (immutable memory), observations of its holes still go in.
        self.freeze_m = 0.0
        self.frozen = Gaussians(torch.zeros(0, 3, device=device), torch.zeros(0, 3, device=device), torch.zeros(0, device=device))
        self._fz_keys = torch.zeros(0, dtype=torch.long, device=device)
        self._ver, self._vis_ver, self._vis = 0, -1, None
        self._fz_edge: list = []
        # r4 sky vote: how often a stored point was looked at, and how often the camera saw SKY where it should be
        self.n_look = torch.zeros(0, device=device)
        self.n_skyv = torch.zeros(0, device=device)
        # W72d: a point observed from far away (noisy depth) is drawn only while the cameras see it; it is never
        # remembered. Stale far points piled up as blobs at the horizon. Memory = what was seen from close.
        self.farflag = torch.zeros(0, dtype=torch.bool, device=device)

    @staticmethod
    def _pkey(xyz: torch.Tensor) -> torch.Tensor:
        ix = torch.floor(xyz[:, 0]).long() + (1 << 20)
        iy = torch.floor(xyz[:, 1]).long() + (1 << 20)
        iz = (torch.floor(xyz[:, 2] / 0.25).long() + (1 << 11)).clamp(0, (1 << 12) - 1)
        return (ix << 34) | (iy << 12) | iz

    def _persist_update(self, xyz: torch.Tensor, t: float) -> None:
        k = torch.unique(self._pkey(xyz))
        if self._pk.numel():
            pos = torch.searchsorted(self._pk, k).clamp(max=self._pk.numel() - 1)
            old = self._pk[pos] == k
            i = pos[old]
            t0, t1, cf = self._pt0.clone(), self._pt1.clone(), self._pconf.clone()
            t0[i] = torch.where(t - t1[i] > self.persist_gap, torch.full_like(t0[i], t), t0[i])
            t1[i] = t
            cf[i] |= (t - t0[i]) >= self.persist_s
            kn = k[~old]
        else:
            t0, t1, cf, kn = self._pt0, self._pt1, self._pconf, k
        if kn.numel():
            tn = torch.full((kn.numel(),), t, dtype=torch.float64, device=self.dev)
            allk = torch.cat([self._pk, kn])
            o = torch.argsort(allk)
            self._pk = allk[o]
            t0, t1 = torch.cat([t0, tn])[o], torch.cat([t1, tn])[o]
            cf = torch.cat([cf, torch.zeros(kn.numel(), dtype=torch.bool, device=self.dev)])[o]
        self._pt0, self._pt1, self._pconf = t0, t1, cf
        if self._pk.numel() > 6_000_000:  # forget cells not seen for max_age
            keep = (t - self._pt1) < self.max_age
            self._pk, self._pt0, self._pt1, self._pconf = self._pk[keep], self._pt0[keep], self._pt1[keep], self._pconf[keep]
        self._t_ins = t

    def _persistent(self, xyz: torch.Tensor) -> torch.Tensor:
        if self._pk.numel() == 0:
            return torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        k = self._pkey(xyz)
        pos = torch.searchsorted(self._pk, k).clamp(max=self._pk.numel() - 1)
        return (self._pk[pos] == k) & self._pconf[pos]

    def _keys(self, xyz: torch.Tensor, lvl: torch.Tensor | int | None = None) -> torch.Tensor:
        if lvl is None:
            ijk = torch.floor(xyz / self.voxel).long() + _OFF
            ijk = ijk.clamp(0, _MASK)
            return (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]
        if isinstance(lvl, int):
            size, lv = self.voxel * (1 << lvl), lvl
            ijk = (torch.floor(xyz / size).long() + _OFF).clamp(0, _MASK)
        else:
            size, lv = self.voxel * torch.pow(2.0, lvl.float()), lvl
            ijk = (torch.floor(xyz / size[:, None]).long() + _OFF).clamp(0, _MASK)
        return (lv << (3 * _BITS)) | (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]

    @staticmethod
    def _fzkey(xyz: torch.Tensor, cell: float = 0.4) -> torch.Tensor:
        ijk = (torch.floor(xyz / cell).long() + (1 << 19)).clamp(0, (1 << 20) - 1)
        return (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]

    def freeze(self, ego_xyz: torch.Tensor) -> int:
        """Move settled, close-seen points beyond freeze_m into the frozen store. Returns how many."""
        if self.freeze_m <= 0 or len(self.static) == 0:
            return 0
        d = torch.linalg.norm(self.static.xyz[:, :2] - ego_xyz[:2], dim=1)
        far_ok = ~self.farflag if self.farflag.shape[0] == len(self.static) else torch.ones_like(d, dtype=torch.bool)
        cand = (d > self.freeze_m) & far_ok & (self._lvl_ok() <= 1)  # <= 5 cm voxels: seen from within ~40 m, i.e. passed
        if int(cand.sum()) < 200_000:
            return 0
        vis = self._visible_mask()
        mv = cand & vis
        n = int(mv.sum())
        if n:
            i = torch.nonzero(mv).squeeze(1)
            self.frozen = _cat(self.frozen, Gaussians(self.static.xyz[i], self.static.rgb[i], self.static.radius[i]))
            self._fz_keys = torch.unique(torch.cat([self._fz_keys, self._fzkey(self.static.xyz[i])]))
            self._fz_edge = (self._fz_edge + [self.static.xyz[i]])[-4:]
        drop = mv | (cand & ~vis & (d > self.freeze_m + 20.0) & False)  # never-shown leftovers far behind: gone
        self._take_idx(torch.nonzero(~drop).squeeze(1))
        fd = torch.linalg.norm(self.frozen.xyz[:, :2] - ego_xyz[:2], dim=1) < self.max_range
        if not bool(fd.all()):
            self.frozen = _take(self.frozen, torch.nonzero(fd).squeeze(1))
        return n

    def _lvl_ok(self) -> torch.Tensor:
        if self.lvl.shape[0] != len(self.static):
            self.lvl = torch.zeros(len(self.static), dtype=torch.long, device=self.dev)
        return self.lvl

    def _lod_suppress(self) -> int:
        """Drop coarse points whose cell holds a confirmed finer point (the same surface seen from closer)."""
        lvl = self._lvl_ok()
        need = max(self.min_obs, self.min_show)
        conf = self.n_obs >= need
        bad = torch.zeros(len(self.static), dtype=torch.bool, device=self.dev)
        for L in range(1, self.lod_max + 1):
            ci = torch.nonzero(lvl == L).squeeze(1)
            fi = torch.nonzero((lvl < L) & conf).squeeze(1)
            if ci.numel() == 0 or fi.numel() == 0:
                continue
            # neighbourhood = a cell 4x the coarse voxel: a far view's depth is off by more than its own voxel, so
            # its point floats just in front of / behind the surface the close view placed (dark discs on the
            # road and walls); the finer points still have to add up to half a coarse voxel's surface
            Ln = min(L + 2, 7)
            ck = self._keys(self.static.xyz[ci], Ln)
            uk, inv = torch.unique(ck, return_inverse=True)
            fk = self._keys(self.static.xyz[fi], Ln)
            pos = torch.searchsorted(uk, fk).clamp(max=uk.numel() - 1)
            # the finer points must cover at least half of the coarse cell's surface (else a hole would open
            # where the close view only caught a corner of it)
            hit = uk[pos] == fk
            cov = torch.zeros(uk.numel(), device=self.dev).index_add_(0, pos[hit], torch.pow(4.0, (lvl[fi][hit] - L).float()))
            bad[ci[(cov >= 0.5)[inv]]] = True
        n = int(bad.sum())
        if n:
            self._take_idx(torch.nonzero(~bad).squeeze(1))
        return n

    def _take_idx(self, idx: torch.Tensor) -> None:
        n0 = len(self.static)
        self._ver += 1
        self.static = _take(self.static, idx)
        self.t_seen = self.t_seen[idx]
        self.n_obs = self.n_obs[idx]
        self.n_ghost = self.n_ghost[idx]
        if self.q.shape[0] == n0:
            self.q = self.q[idx]
        if self.cw.shape[0] == n0:
            self.cw = self.cw[idx]
        if self.lvl.shape[0] == n0:
            self.lvl = self.lvl[idx]
        if self.farflag.shape[0] == n0:
            self.farflag = self.farflag[idx]
        if self.n_look.shape[0] == n0:
            self.n_look, self.n_skyv = self.n_look[idx], self.n_skyv[idx]

    def insert_static(self, g: Gaussians, t: float, ground_z: float | None = None) -> None:
        """ground_z (W36, keep="best"): road-level voxels keep the BRIGHTEST of their near-best-quality
        observations, so transient shadows (passing cars, people, our own car) never stay baked into the road;
        permanent shadows (buildings) have no bright observation and stay."""
        if len(g) == 0:
            return
        self._ver += 1
        if self._fz_keys.numel():  # frozen cells are immutable
            kq = self._fzkey(g.xyz)
            pos = torch.searchsorted(self._fz_keys, kq).clamp(max=self._fz_keys.numel() - 1)
            free = self._fz_keys[pos] != kq
            if not bool(free.all()):
                g = Gaussians(g.xyz[free], g.rgb[free], g.radius[free], q=g.q[free] if g.q is not None else None,
                              far=g.far[free] if g.far is not None else None)
        far_new = g.far if g.far is not None else torch.zeros(len(g), dtype=torch.bool, device=self.dev)
        if self.persist_s > 0:
            self._persist_update(g.xyz, t)
        self._t_ins = t
        # one Gaussian survives per voxel, so it must be at least voxel-sized to keep surfaces closed
        q_new = g.q if g.q is not None else g.radius.clone()  # footprint on the surface: keep="best" score
        if self.lod:
            # footprint of the view on the surface: across the ray (radius / 0.7 = one pixel) x sqrt(grazing stretch)
            stretch = (q_new / g.radius.clamp(min=1e-6)).clamp(1.0, 20.0)
            foot = g.radius / 0.7 * torch.sqrt(stretch).clamp(max=2.0)  # foliage: depth noise, not grazing
            lv_new = torch.round(torch.log2((foot / self.voxel).clamp(min=1.0))).long().clamp(0, self.lod_max)
            g = Gaussians(g.xyz, g.rgb, torch.maximum(g.radius, self.voxel * 0.8 * torch.pow(2.0, lv_new.float())))
        else:
            lv_new = torch.zeros(len(g), dtype=torch.long, device=self.dev)
            g = Gaussians(g.xyz, g.rgb, g.radius.clamp(min=self.voxel * 0.8))
        if self.min_obs > 1:
            self._fuse(g, t)
            return
        allg = _cat(self.static, g)
        t_all = torch.cat([self.t_seen, torch.full((len(g),), t, dtype=torch.float64, device=self.dev)])
        n_all = torch.cat([self.n_obs, torch.zeros(len(g), device=self.dev)])
        gh_all = torch.cat([self.n_ghost, torch.zeros(len(g), device=self.dev)])
        is_new = torch.cat([torch.zeros(len(self.static), dtype=torch.long, device=self.dev),
                            torch.ones(len(g), dtype=torch.long, device=self.dev)])
        lv_all = torch.cat([self._lvl_ok(), lv_new])
        far_old = self.farflag if self.farflag.shape[0] == len(self.static) else torch.zeros(len(self.static), dtype=torch.bool, device=self.dev)
        far_all = torch.cat([far_old, far_new])
        keys = self._keys(allg.xyz, lv_all) if self.lod else self._keys(allg.xyz)
        q_all = torch.cat([self.q if self.q.shape[0] == len(self.static) else self.static.radius, q_new])
        if self.keep == "best":  # within a voxel the smallest footprint sorts last (ties: newer last)
            score = -q_all * 1e3 + is_new.float() * 1e-3
            if ground_z is not None and self.shadow_free_ground:
                uk, kinv = torch.unique(keys, return_inverse=True)
                qmin = torch.full((uk.shape[0],), 1e9, device=self.dev).scatter_reduce_(0, kinv, q_all, "amin")
                z = allg.xyz[:, 2]
                ground = (z > ground_z - 0.8) & (z < ground_z + 0.4)
                # r19: ground_q_floor: every view sharper than this footprint counts as good enough, so the darker rear
                # cameras (closest to the road right behind the car) do not repaint our own path in sawtooth wedges
                ok = ground & (q_all <= torch.clamp(qmin[kinv] * 2.0, min=self.ground_q_floor) + 1e-6)
                score = torch.where(ok, 1e6 + allg.rgb.mean(1) * 1e3 + is_new.float() * 1e-3, score)
            pre = torch.argsort(score, stable=True)
            order = pre[torch.argsort(keys[pre], stable=True)]
        else:
            order = torch.argsort(keys * 2 + is_new)  # within a voxel, new observations sort last
        _, inv, counts = torch.unique_consecutive(keys[order], return_inverse=True, return_counts=True)
        last = order[torch.cumsum(counts, 0) - 1]
        m = counts.shape[0]
        isn = is_new[order].float()
        old_n = torch.zeros(m, device=self.dev).index_add_(0, inv, n_all[order] * (1 - isn))
        hit = torch.zeros(m, device=self.dev).scatter_reduce_(0, inv, isn, "amax")
        self.static = _take(allg, last)
        if self.color_fuse:
            cw_old = self.cw if self.cw.shape[0] == n_all.shape[0] - len(g) else torch.ones(n_all.shape[0] - len(g), device=self.dev)
            w_base = torch.cat([cw_old.clamp(max=6.0), torch.ones(len(g), device=self.dev)])[order]
            qo = q_all[order].clamp(min=1e-4)
            qmin = torch.full((m,), 1e9, device=self.dev).scatter_reduce_(0, inv, qo, "amin")
            w = w_base * (qmin[inv] / qo) ** 2 * (qo <= qmin[inv] * 1.5).float()
            wsum = torch.zeros(m, device=self.dev).index_add_(0, inv, w)
            col = torch.zeros(m, 3, device=self.dev).index_add_(0, inv, allg.rgb[order] * w[:, None]) / wsum.clamp(min=1e-6)[:, None]
            self.static = Gaussians(self.static.xyz, col, self.static.radius)
            self.cw = wsum
        self.q = q_all[last]
        # seen time = latest observation of the voxel (with keep="best" the kept one may be older)
        self.t_seen = torch.full((m,), -1e9, dtype=torch.float64, device=self.dev).scatter_reduce_(0, inv, t_all[order], "amax")
        self.n_obs = old_n + hit  # number of updates that observed this voxel (confidence)
        self.n_ghost = gh_all[last]
        self.lvl = lv_all[last]
        self.farflag = far_all[last]
        n_old_ = n_all.shape[0] - len(g)
        if self.n_look.shape[0] == n_old_:
            z_ = torch.zeros(len(g), device=self.dev)
            self.n_look, self.n_skyv = torch.cat([self.n_look, z_])[last], torch.cat([self.n_skyv, z_])[last]
        else:
            self.n_look, self.n_skyv = torch.zeros(len(last), device=self.dev), torch.zeros(len(last), device=self.dev)
        if self.lod:
            self._lod_suppress()
            self._n_ins += 1
            if self._n_ins % 10 == 0 and self.dev.type == "cuda":  # the growing tensors fragment the allocator
                torch.cuda.empty_cache()

    def _fuse(self, g: Gaussians, t: float) -> None:
        """Running average per voxel; n_obs counts separate updates that hit the voxel."""
        n_old, dev = len(self.static), self.dev
        allg = _cat(self.static, g)
        w = torch.cat([self.n_obs.clamp(max=8.0), torch.ones(len(g), device=dev)])  # old weight capped: adapts
        is_new = torch.cat([torch.zeros(n_old, device=dev), torch.ones(len(g), device=dev)])
        keys, inv = torch.unique(self._keys(allg.xyz), return_inverse=True)
        m = keys.shape[0]
        wsum = torch.zeros(m, device=dev).index_add_(0, inv, w)
        xyz = torch.zeros(m, 3, device=dev).index_add_(0, inv, allg.xyz * w[:, None]) / wsum[:, None]
        rgb = torch.zeros(m, 3, device=dev).index_add_(0, inv, allg.rgb * w[:, None]) / wsum[:, None]
        rad = torch.full((m,), 1e9, device=dev).scatter_reduce_(0, inv, allg.radius, "amin")
        hit = torch.zeros(m, device=dev).scatter_reduce_(0, inv, is_new, "amax")
        n_prev = torch.zeros(m, device=dev).index_add_(0, inv[:n_old], self.n_obs) if n_old else torch.zeros(m, device=dev)
        t_prev = torch.full((m,), -1e9, dtype=torch.float64, device=dev)
        if n_old:
            t_prev.scatter_reduce_(0, inv[:n_old], self.t_seen, "amax")
        self.static = Gaussians(xyz, rgb, rad)
        self.q = rad.clone()
        self.n_obs = n_prev + hit
        self.n_ghost = torch.zeros(m, device=dev)
        self.t_seen = torch.where(hit > 0, torch.full_like(t_prev, t), t_prev)

    def set_transient(self, g: Gaussians) -> None:
        """Moving-object Gaussians from the latest update only (photos-only geometry has no tracks yet)."""
        self.transient = g

    def carve_near(self, pts: torch.Tensor, cell: float = 0.4) -> int:
        """Remove static Gaussians sharing a coarse cell with any of `pts` (e.g. currently moving pixels)."""
        if pts.shape[0] == 0 or len(self.static) == 0:
            return 0

        def key(x):
            ijk = (torch.floor(x / cell).long() + (1 << 19)).clamp(0, (1 << 20) - 1)
            return (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]

        ks = torch.unique(key(pts))
        kp = key(self.static.xyz)
        pos = torch.searchsorted(ks, kp).clamp(max=ks.numel() - 1)
        return self.carve(lambda xyz: ks[pos] == kp)

    def update_objects(self, boxes, obs, t_now: float) -> None:
        self.objects.update(boxes, obs, t_now)

    def ground_color(self, ego_xyz: torch.Tensor, radius_m: float = 20.0) -> torch.Tensor | None:
        """Median colour of static Gaussians on the ground near the ego car (for the ground fallback)."""
        if len(self.static) == 0:
            return None
        d = self.static.xyz - ego_xyz
        sel = (d[:, :2].norm(dim=1) < radius_m) & (d[:, 2].abs() < 0.3)
        if int(sel.sum()) < 100:
            return None
        return self.static.rgb[sel].median(dim=0).values

    def carve(self, inside_fn) -> int:
        """Remove static Gaussians for which inside_fn(xyz) is True (e.g. inside moving objects). Returns count."""
        if len(self.static) == 0:
            return 0
        bad = inside_fn(self.static.xyz)
        n = int(bad.sum())
        if n:
            self._take_idx(torch.nonzero(~bad).squeeze(1))
        return n

    def cull(self, ego_xyz: torch.Tensor, t: float) -> None:
        self._n_cull = getattr(self, "_n_cull", 0) + 1
        if self.freeze_m > 0 and self._n_cull % 10 == 0:
            self.freeze(ego_xyz)
        d = torch.linalg.norm(self.static.xyz[:, :2] - ego_xyz[:2], dim=1)
        age = t - self.t_seen
        keep = (d < self.max_range) & (age < self.max_age)
        conf = self.n_obs >= max(self.min_obs, self.min_show)
        if self.lod:  # a point nobody confirmed within 2 s is a one-off (noise, a mover): it only fills the cap
            keep &= conf | (age < self.unconfirmed_keep_s)
            if self.farflag.shape[0] == len(self.static):
                keep &= ~self.farflag | (age < 1.0)
        if int(keep.sum()) > self.max_static:  # beyond the cap: the stalest go
            rank = torch.where(keep, age, torch.full_like(age, float("inf")))  # (fresh unconfirmed points must
            # survive: dropping them first meant nothing new was ever confirmed once the cap was reached)
            keep = torch.zeros_like(keep)
            keep[torch.argsort(rank)[: self.max_static]] = True
        if not bool(keep.all()):
            if self.archive is not None:
                # world archive: confirmed points that only leave the live window (too far behind / too old / over the
                # cap) are kept for the full map of the drive. Copied to host memory by a worker thread, so the live
                # loop only pays for one index select
                gone = torch.nonzero(~keep & conf).squeeze(1)
                if gone.numel():
                    self._archive_q.put((self.static.xyz[gone], self.static.rgb[gone], self.static.radius[gone]))
            self._take_idx(torch.nonzero(keep).squeeze(1))

    def enable_archive(self) -> None:
        import queue
        import threading

        self.archive, self._archive_q = [], queue.Queue()

        def work():
            while True:
                item = self._archive_q.get()
                if item is None:
                    return
                x, c, r = item
                self.archive.append((x.cpu().numpy().astype("float32"), (c.clamp(0, 1) * 255).byte().cpu().numpy(),
                                     r.cpu().numpy().astype("float16")))
        self._archive_t = threading.Thread(target=work, daemon=True)
        self._archive_t.start()

    def archive_arrays(self):
        """(xyz, rgb uint8, radius) of everything archived so far (blocks until the worker has caught up)."""
        import numpy as np

        if self.archive is None:
            return None
        self._archive_q.put(None)
        self._archive_t.join()
        if not self.archive:
            return np.zeros((0, 3), "float32"), np.zeros((0, 3), "uint8"), np.zeros((0,), "float16")
        xyz, rgb, rad = (np.concatenate([a[k] for a in self.archive]) for k in range(3))
        # far points are re-observed and leave the window again every update: keep the newest per map voxel
        key = np.floor(xyz.astype(np.float64) / self.voxel).astype(np.int64)
        key = (key[:, 0] << 42) ^ (key[:, 1] << 21) ^ key[:, 2]
        _, idx = np.unique(key[::-1], return_index=True)
        idx = len(key) - 1 - idx
        return xyz[idx], rgb[idx], rad[idx]

    def sky_vote(self, views: dict, max_dist: float = 80.0, min_looks: int = 4, frac: float = 0.6) -> int:
        """Remove stored points that the cameras keep seeing SKY through (loose dots round tree crowns, roof lines,
        poles and overhead signs: a depth edge put foreground colour at a wrong depth, or sky colour on a point).
        A point is looked at when it projects inside a camera image closer than max_dist; the look is a sky vote
        when that pixel is sky (sky colour and no depth-model disparity). Dropped after >= min_looks looks with
        >= frac sky votes. A real thin object covers its own pixel, which is then not sky."""
        if views is None or "sky" not in views or len(self.static) == 0:
            return 0
        n = len(self.static)
        if self.n_look.shape[0] != n:
            self.n_look, self.n_skyv = torch.zeros(n, device=self.dev), torch.zeros(n, device=self.dev)
        D, T_cw, K, SKY = views["D"], views["T_cw"], views["K"], views["sky"]
        C, GH, GW = D.shape
        rig = -(T_cw[0, :3, :3].T @ T_cw[0, :3, 3])
        sub = torch.nonzero((self.static.xyz - rig).norm(dim=1) < max_dist + 6.0).squeeze(1)
        if sub.numel() == 0:
            return 0
        p = self.static.xyz[sub]
        look = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        sky = torch.zeros_like(look)
        solid = torch.zeros_like(look)
        for c in range(C):
            q = p @ T_cw[c, :3, :3].T + T_cw[c, :3, 3]
            z = q[:, 2]
            zc = z.clamp(min=1e-3)
            u = (K[c, 0, 0] * q[:, 0] / zc + K[c, 0, 2]).long()
            v = (K[c, 1, 1] * q[:, 1] / zc + K[c, 1, 2]).long()
            inb = (z > 1.0) & (z < max_dist) & (u >= 2) & (u < GW - 2) & (v >= 2) & (v < GH - 2)
            uc, vc = u.clamp(0, GW - 1), v.clamp(0, GH - 1)
            look |= inb
            sky |= inb & SKY[c, vc, uc]
            solid |= inb & ~SKY[c, vc, uc] & (D[c, vc, uc] > 0) & (D[c, vc, uc] < z * 1.15 + 0.5)  # seen, or hidden behind something
        vote = sky & ~solid
        self.n_look[sub] += look.float()
        self.n_skyv[sub] += vote.float()
        bad = (self.n_look >= min_looks) & (self.n_skyv >= frac * self.n_look)
        if not bool(bad.any()):
            return 0
        return self.carve(lambda xyz: bad)

    def carve_free_space(self, views: dict, max_dist: float = 45.0, confirm: int = 2, ratio: float = 0.96) -> int:
        """Remove static Gaussians that the cameras currently see THROUGH (observed depth along the ray is
        clearly farther): stale copies of things that moved away. Needs `confirm` consecutive updates."""
        if views is None or len(self.static) == 0:
            return 0
        D, T_cw, K = views["D"], views["T_cw"], views["K"]
        C, GH, GW = D.shape
        # W73: only points within reach of the test (max_dist of the rig) are projected, not the whole map
        rig = -(T_cw[0, :3, :3].T @ T_cw[0, :3, 3])
        sub = torch.nonzero((self.static.xyz - rig).norm(dim=1) < max_dist + 6.0).squeeze(1)
        if sub.numel() == 0:
            return 0
        p = self.static.xyz[sub]
        ghost = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        agree = torch.zeros_like(ghost)
        coarse_ghost = torch.zeros_like(ghost)
        size = self.voxel * torch.pow(2.0, self._lvl_ok()[sub].float()) if self.lod else None
        for c in range(C):
            q = p @ T_cw[c, :3, :3].T + T_cw[c, :3, 3]
            z = q[:, 2]
            zc = z.clamp(min=1e-3)
            u = (K[c, 0, 0] * q[:, 0] / zc + K[c, 0, 2]).long()
            v = (K[c, 1, 1] * q[:, 1] / zc + K[c, 1, 2]).long()
            inb = (z > 1.0) & (z < max_dist) & (u >= 0) & (u < GW) & (v >= 0) & (v < GH)
            d_obs = D[c, v.clamp(0, GH - 1), u.clamp(0, GW - 1)]
            seen = inb & (d_obs > 0)
            ghost |= seen & (z < d_obs * ratio - 0.25)  # tight for LiDAR (0.96); looser for camera depth
            agree |= seen & ((z - d_obs).abs() < 0.08 * d_obs + 0.1)
            if size is not None:
                # W72g: a point stored from a far view (voxel much larger than this camera's pixel at that depth) that
                # hovers in front of what this closer, sharper view measures is the far view's depth error: the
                # closer view wins (grey discs floating in front of walls and over the road)
                coarse_ghost |= seen & (size > 3.0 * z / K[c, 0, 0]) & (z < d_obs - (0.03 * d_obs + 0.10))
        if size is not None:
            agree = agree & ~coarse_ghost
            ghost = ghost | coarse_ghost
        ng = self.n_ghost[sub]
        self.n_ghost[sub] = torch.where(ghost & ~agree, ng + 1, torch.where(agree, torch.zeros_like(ng), ng))
        if not bool((self.n_ghost[sub] >= confirm).any()):
            return 0
        return self.carve(lambda xyz: self.n_ghost >= confirm)

    def _visible_mask(self) -> torch.Tensor:
        need = max(self.min_obs, self.min_show)
        keep = self.n_obs >= need if need > 1 else torch.ones(len(self.static), dtype=torch.bool, device=self.dev)
        if self.persist_s > 0 and len(self.static):
            keep &= self._persistent(self.static.xyz) | (self.t_seen >= self._t_ins - 0.06)
        if self.farflag.shape[0] == len(self.static) and len(self.static):
            # far (AI-depth) points: exactly what the cameras see this moment. No confirmation needed (their depth
            # jumps by more than a voxel between frames, so they never confirmed and the far scene was missing)
            keep = torch.where(self.farflag, self.t_seen >= self._t_ins - 0.16, keep)
        if self.min_nb > 0 and len(self.static):
            keep &= self._dense(self.static.xyz, keep, (4 ** self._lvl_ok()) if self.lod else None)
        return keep

    def debug_gates(self) -> dict:
        """Which gate hides each stored static point (RV_DBG_BEV): shown / too few observations / not persistent /
        too few neighbours. Memory that exists but is not drawn."""
        n = len(self.static)
        one = torch.ones(n, dtype=torch.bool, device=self.dev)
        need = max(self.min_obs, self.min_show)
        g_obs = self.n_obs >= need if need > 1 else one
        g_per = (self._persistent(self.static.xyz) | (self.t_seen >= self._t_ins - 0.06)) if self.persist_s > 0 and n else one
        g_nb = self._dense(self.static.xyz, g_obs & g_per, (4 ** self._lvl_ok()) if self.lod else None) if self.min_nb > 0 and n else one
        return {"obs": g_obs, "persist": g_per, "dense": g_nb}

    def visible_static(self) -> Gaussians:
        if self._vis_ver == self._ver and self._vis is not None:
            return self._vis
        keep = self._visible_mask()
        st = self.static if bool(keep.all()) else _take(self.static, torch.nonzero(keep).squeeze(1))
        if len(self.frozen):
            st = _cat(st, self.frozen)
        self._vis, self._vis_ver = st, self._ver
        return st

    def _dense(self, xyz: torch.Tensor, valid: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        """True where the 3x3x3 block of coarse cells around a point holds >= min_neighbors valid points."""
        c = self.nb_cell
        ijk = (torch.floor(xyz / c).long() + (1 << 19)).clamp(1, (1 << 20) - 2)
        key = lambda a: (a[:, 0] << 40) | (a[:, 1] << 20) | a[:, 2]  # noqa: E731
        kv = key(ijk[valid])
        wv = w[valid] if w is not None else torch.ones(kv.shape[0], dtype=torch.long, device=xyz.device)
        if self._fz_edge:  # points frozen recently still count as neighbours (no thinned ring at the freeze boundary)
            ex = torch.cat(self._fz_edge)
            kv = torch.cat([kv, key((torch.floor(ex / c).long() + (1 << 19)).clamp(1, (1 << 20) - 2))])
            wv = torch.cat([wv, torch.full((ex.shape[0],), 2, dtype=torch.long, device=xyz.device)])
        ks, kinv = torch.unique(kv, return_inverse=True)  # one coarse point stands for 4^level fine ones
        cnt = torch.zeros(ks.numel(), dtype=torch.long, device=xyz.device).index_add_(0, kinv, wv)
        if ks.numel() == 0:
            return torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        # neighbour sums per occupied cell (far fewer cells than points), then looked up per point (W33: ~10x faster)
        uq, inv = torch.unique(key(ijk), return_inverse=True)
        cells = torch.stack([(uq >> 40) & 0xFFFFF, (uq >> 20) & 0xFFFFF, uq & 0xFFFFF], 1)
        tot_c = torch.zeros(uq.shape[0], dtype=torch.long, device=xyz.device)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    kq = key(cells + torch.tensor([dx, dy, dz], device=xyz.device))
                    pos = torch.searchsorted(ks, kq).clamp(max=ks.numel() - 1)
                    tot_c += torch.where(ks[pos] == kq, cnt[pos], torch.zeros_like(cnt[pos]))
        tot = tot_c[inv]
        return tot >= self.min_nb

    def snapshot(self) -> MapSnapshot:
        o = self.objects
        if self.symmetry:
            loc, rgb, rad, tid = o.completed()
        else:
            m_ = o.solid_mask()
            loc, rgb, rad, tid = o.local[m_], o.rgb[m_], o.radius[m_], o.tid[m_]
        return MapSnapshot(self.visible_static(), (loc, rgb, rad, tid, o.c, o.R, o.v, o.t_ref, o.w), self.transient)

    def gather(self, t: float) -> tuple[Gaussians, int, int]:
        """All Gaussians at time t: static map + object memory at the tracks' extrapolated poses."""
        obj = self.objects.gather(t)
        st = self.visible_static()
        return _cat(st, obj), len(st), len(obj)
