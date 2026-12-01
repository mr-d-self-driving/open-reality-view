"""Ego car v2: a detailed mid-size electric crossover body (Model-Y-class proportions) with per-frame physically
based shading: clear-coat paint, glass and chrome reflect the REAL sky panorama and road around the car (Fresnel),
so the car sits in the scene the way Tesla's Reality View car does.

Geometry is built once (smoothed occupancy field -> sub-voxel surface points with normals + material ids); every
frame `shade()` computes view-dependent colours on the GPU. Ego frame (AV2): origin at the rear axle centre on the
ground, x forward, y left, z up.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates

WHEELBASE = 2.89
X_REAR, X_FRONT = -0.99, 3.76
HALF_W = 0.955
WHEEL_R, WHEEL_W = 0.355, 0.255
PAINT, GLASS, TYRE, RIM, TAIL, HEAD, TRIM, SHADOW = range(8)

# side silhouette (x, z): roof line rear -> front, and the lower edge (sill / bumpers)
_TOP = np.array([
    [-0.99, 0.52], [-1.03, 0.72], [-1.02, 0.92], [-0.95, 1.03], [-0.80, 1.12], [-0.45, 1.33], [-0.05, 1.50],
    [0.40, 1.60], [0.90, 1.63], [1.45, 1.58], [1.80, 1.47], [2.20, 1.18], [2.42, 1.02], [2.80, 0.97],
    [3.30, 0.92], [3.60, 0.83], [3.74, 0.68], [3.78, 0.50],
])
_BOT = np.array([[-0.99, 0.36], [-0.70, 0.22], [3.30, 0.22], [3.76, 0.36]])
_BELT = np.array([[-0.95, 1.02], [0.50, 1.04], [2.30, 1.03], [2.50, 1.00]])  # window line (rises slightly)


def _interp(tab, x):
    return np.interp(x, tab[:, 0], tab[:, 1])


def _half_width(x, z):
    belt = _interp(_BELT, x)
    roof = _interp(_TOP, x)
    t = np.clip((z - belt) / np.maximum(roof - belt, 1e-3), 0, 1)
    w = np.where(z < belt, HALF_W - 0.06 * np.clip((0.55 - z) / 0.35, 0, 1) ** 2,  # lower body tucks in
                 HALF_W - 0.04 - 0.27 * t ** 1.3)  # greenhouse tumblehome
    nose = np.clip((X_FRONT - x) / 0.55, 0, 1)
    tail = np.clip((x - X_REAR) / 0.35, 0, 1)
    return w * (0.72 + 0.28 * np.sqrt(np.minimum(nose, tail)))  # rounded corners in plan view


def build(voxel: float = 0.016) -> dict[str, np.ndarray]:
    """Surface points of the car: xyz, normal (ego frame), mat (material id), base colour."""
    pad = 0.12
    xs = np.arange(X_REAR - pad, X_FRONT + pad, voxel)
    ys = np.arange(-HALF_W - pad - 0.12, HALF_W + pad + 0.12, voxel)
    zs = np.arange(0.0, 1.75, voxel)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    body = (Z > _interp(_BOT, X)) & (Z < _interp(_TOP, X)) & (np.abs(Y) < _half_width(X, Z)) \
        & (X > X_REAR - 0.05) & (X < X_FRONT)
    for xc in (0.0, WHEELBASE):  # wheel arches
        body &= ~((np.hypot(X - xc, Z - WHEEL_R) < WHEEL_R + 0.07) & (np.abs(Y) > HALF_W - 0.30))
    # side mirrors
    mir = (np.abs(X - 2.28) < 0.11) & (np.abs(np.abs(Y) - (HALF_W + 0.07)) < 0.10) & (np.abs(Z - 1.08) < 0.06)
    occ = gaussian_filter((body | mir).astype(np.float32), sigma=2.2)  # rounded, smooth panels
    # wheels: tyre torus-ish cylinder, kept sharp (not smoothed with the body)
    wheel = np.zeros_like(body)
    for xc in (0.0, WHEELBASE):
        r = np.hypot(X - xc, Z - WHEEL_R)
        wheel |= (r < WHEEL_R) & (np.abs(Y) > HALF_W - WHEEL_W - 0.02) & (np.abs(Y) < HALF_W - 0.01)
    occ = np.maximum(occ, wheel.astype(np.float32))

    g = np.stack(np.gradient(occ, voxel), -1)
    solid = occ > 0.5
    p_ = np.pad(solid, 1)
    inner = p_[2:, 1:-1, 1:-1] & p_[:-2, 1:-1, 1:-1] & p_[1:-1, 2:, 1:-1] & p_[1:-1, :-2, 1:-1] \
        & p_[1:-1, 1:-1, 2:] & p_[1:-1, 1:-1, :-2]
    surf = solid & ~inner
    gi = g[surf]
    gn = np.linalg.norm(gi, axis=1, keepdims=True) + 1e-6
    n = -gi / gn
    # sub-voxel: move each point onto the 0.5 iso-surface along the gradient (smooth, no voxel staircase)
    xyz = np.stack([X[surf], Y[surf], Z[surf]], 1) + n * ((occ[surf] - 0.5) / gn[:, 0])[:, None]
    # shading normals from a smoother field (no banding in the reflections), sampled at the surface points
    occ_s = gaussian_filter(occ, sigma=2.5)
    gs = np.stack(np.gradient(occ_s, voxel), -1)
    idx = ((xyz - np.array([xs[0], ys[0], zs[0]])) / voxel).T
    ns = -np.stack([map_coordinates(gs[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
    ok = np.linalg.norm(ns, axis=1) > 1e-3
    n[ok] = ns[ok] / np.linalg.norm(ns[ok], axis=1, keepdims=True)
    x, y, z = xyz.T

    mat = np.full(len(x), PAINT)
    belt, roof = _interp(_BELT, x), _interp(_TOP, x)
    is_wheel = wheel[surf] & (occ[surf] >= 0.99) & (np.abs(y) > HALF_W - WHEEL_W - 0.05)
    side_glass = (z > belt + 0.05) & (z < roof - 0.05) & (x > -0.72) & (x < 2.30) & (np.abs(n[:, 2]) < 0.75)
    side_glass &= ~((x > 1.02) & (x < 1.12)) & ~((x > -0.05) & (x < 0.05))  # B / C pillars
    windshield = (x > 1.72) & (x < 2.42) & (z > belt) & (n[:, 0] > 0.25) & (np.abs(y) < HALF_W - 0.12)
    rear_win = (x < -0.30) & (x > -0.92) & (z > 1.08) & (z < 1.50) & (n[:, 0] < -0.25) & (np.abs(y) < HALF_W - 0.18)
    roof_glass = (n[:, 2] > 0.85) & (x > -0.35) & (x < 1.72) & (np.abs(y) < 0.58)
    mat[side_glass | windshield | rear_win | roof_glass] = GLASS
    # black trim: window surround, lower cladding, mirror caps' base
    trim = ((np.abs(z - belt) < 0.025) & (x > -0.75) & (x < 2.35)) | ((z < 0.33) & (np.abs(n[:, 2]) < 0.8))
    under = n[:, 2] < -0.45  # underside
    arch = np.zeros(len(x), bool)
    for xa in (0.0, WHEELBASE):
        arch |= (np.hypot(x - xa, z - WHEEL_R) < WHEEL_R + 0.12) & (np.abs(y) < HALF_W - 0.02) & ~is_wheel
    mat[(trim | under | arch) & (mat == PAINT)] = TRIM
    # lights: slim headlights, rear light bar across the tailgate
    head = (x > 3.58) & (n[:, 0] > 0.45) & (np.abs(z - 0.74) < 0.03) & (np.abs(y) > 0.45) & (np.abs(y) < 0.82)
    tail = (x < -0.85) & (n[:, 0] < -0.3) & (np.abs(z - 0.94) < 0.04) & (np.abs(y) < 0.86)
    mat[head] = HEAD
    mat[tail] = TAIL
    # wheels: tyre outside the rim radius; rim = 5 spokes with dark gaps
    xc = np.where(x > 1.4, WHEELBASE, 0.0)
    r = np.hypot(x - xc, z - WHEEL_R)
    ang = np.arctan2(z - WHEEL_R, x - xc)
    spoke = np.cos(5 * ang) > 0.35
    face = np.abs(y) > HALF_W - 0.05
    mat[is_wheel] = TYRE
    mat[is_wheel & face & (r < 0.235) & (spoke | (r < 0.07) | (r > 0.215))] = RIM
    # door seams (thin dark lines)
    seam = (mat == PAINT) & (z < belt) & (z > 0.30) & ((np.abs(x - 1.05) < 0.008) | (np.abs(x + 0.02) < 0.008)
                                                     | (np.abs(x - 2.28) < 0.008))
    mat[seam] = TRIM

    # contact shadow (soft ellipse on the road)
    sx, sy = np.meshgrid(np.arange(X_REAR - 0.3, X_FRONT + 0.3, voxel * 2), np.arange(-1.2, 1.2, voxel * 2), indexing="ij")
    e = ((sx - 1.40) / 2.80) ** 2 + (sy / 1.18) ** 2
    m = e < 1
    sh = np.stack([sx[m], sy[m], np.full(m.sum(), 0.012)], 1)
    xyz = np.concatenate([xyz, sh])
    n = np.concatenate([n, np.tile([[0, 0, 1.0]], (len(sh), 1))])
    shade = np.concatenate([np.zeros(len(x)), 0.25 + 0.6 * e[m] ** 1.5])  # shadow darkness (0 = black)
    mat = np.concatenate([mat, np.full(len(sh), SHADOW)])
    return {"xyz": xyz.astype(np.float32), "n": n.astype(np.float32), "mat": mat.astype(np.int64),
            "shadow": shade.astype(np.float32), "voxel": voxel}


class EgoCar:
    """GPU-side car: geometry once, shading per frame."""

    def __init__(self, device: torch.device, voxel: float = 0.016, paint=(0.60, 0.61, 0.63), sky_tint: float = 1.0,
                 light: float = 1.45):
        c = build(voxel)
        t = lambda a, dt=torch.float32: torch.from_numpy(a).to(device=device, dtype=dt)  # noqa: E731
        self.xyz, self.n, self.mat, self.sh = t(c["xyz"]), t(c["n"]), t(c["mat"], torch.long), t(c["shadow"])
        self.radius = torch.full((self.xyz.shape[0],), voxel * 1.1, device=device)
        self.radius[self.mat == SHADOW] = voxel * 1.6
        self.paint = torch.tensor(paint, device=device)
        self.dev = device
        self.sky_tint, self.light = float(sky_tint), float(light)  # <1: diffuse light is whiter than the sky (sun)

    @torch.no_grad()
    def shade(self, R_we: torch.Tensor, t_we: torch.Tensor, eye_w: torch.Tensor, sky, ground_rgb) -> tuple:
        """World xyz, rgb, radius for this frame. sky: SkyPanorama or None; ground_rgb: (3,) road colour."""
        p = self.xyz @ R_we.T + t_we
        n = self.n @ R_we.T
        dev = self.dev
        g = ground_rgb if ground_rgb is not None else torch.tensor([0.40, 0.40, 0.41], device=dev)
        sky_avg = torch.tensor([0.72, 0.80, 0.90], device=dev)
        if sky is not None and sky.filled is not None:
            sky_avg = sky.filled[: sky.h // 2].reshape(-1, 3).mean(0).clamp(min=0.55)
        v = F.normalize(p - eye_w, dim=-1)  # view direction (towards the surface)
        r = v - 2 * (v * n).sum(-1, keepdim=True) * n
        cos = (-(v * n).sum(-1)).clamp(0, 1)
        up = (n[:, 2:3] * 0.5 + 0.5)
        sky_d = sky_avg.mean() + (sky_avg - sky_avg.mean()) * self.sky_tint  # diffuse light: sun + sky, not pure sky blue
        irr = self.light * (sky_d * up + g * (1 - up) * 0.9)  # diffuse light from sky above / road below (+ sun fill)
        horizon = sky_avg * 0.85 + g * 0.15
        if sky is not None:
            env_up = sky.lookup(F.normalize(r * torch.tensor([1, 1, 1.0], device=dev), dim=-1), sky_avg)
        else:
            env_up = sky_avg.expand_as(r)
        k = (r[:, 2:3] / 0.08).clamp(-1, 1)  # reflection of the road below the horizon, sky above
        env = torch.where(k > 0, horizon * (1 - k) + env_up * k, horizon * (1 + k) + g * (-k))
        fres = lambda f0: f0 + (1 - f0) * (1 - cos) ** 5  # noqa: E731
        sun = (n @ F.normalize(torch.tensor([0.35, 0.3, 0.88], device=dev), dim=0)).clamp(min=0)[:, None]
        m = self.mat
        rgb = torch.zeros_like(p)
        # paint: diffuse + metallic flake tint + clear-coat reflection
        pd = self.paint * irr * (0.75 + 0.35 * sun)
        f = fres(0.05)[:, None]
        paint = pd * (1 - f) + env * (0.18 * self.paint / self.paint.mean() + f)
        rgb = torch.where((m == PAINT)[:, None], paint, rgb)
        fg = fres(0.06)[:, None]
        glass = torch.tensor([0.02, 0.025, 0.03], device=dev) + env * (0.10 + 0.9 * fg)
        rgb = torch.where((m == GLASS)[:, None], glass, rgb)
        trim = torch.tensor([0.035, 0.035, 0.04], device=dev) * irr * 2 + env * 0.06
        rgb = torch.where((m == TRIM)[:, None], trim, rgb)
        tyre = torch.tensor([0.045, 0.045, 0.05], device=dev) * irr * 1.6
        rgb = torch.where((m == TYRE)[:, None], tyre, rgb)
        rim = torch.tensor([0.30, 0.31, 0.33], device=dev) * irr + env * 0.45
        rgb = torch.where((m == RIM)[:, None], rim, rgb)
        rgb = torch.where((m == TAIL)[:, None], torch.tensor([0.85, 0.06, 0.06], device=dev) + env * 0.1, rgb)
        rgb = torch.where((m == HEAD)[:, None], torch.tensor([0.95, 0.96, 0.98], device=dev).expand_as(rgb), rgb)
        rgb = torch.where((m == SHADOW)[:, None], g * self.sh[:, None], rgb)
        return p, rgb.clamp(0, 1), self.radius
