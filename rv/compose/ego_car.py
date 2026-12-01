"""Ego car: a procedural Model-Y-like body built as Gaussians in the ego frame, rendered inside the scene
(so occlusion is correct), with environment-lit metallic paint and dark reflective glass.

Ego frame (AV2): origin at the rear axle centre on the ground, x forward, y left, z up.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

WHEELBASE = 2.89
X_REAR, X_FRONT = -0.98, 3.80
HALF_W = 0.96

# side profile: (x, z_top) of the upper surface, rear to front
_TOP = np.array([
    [-0.98, 0.55], [-1.00, 0.80], [-0.95, 1.00], [-0.80, 1.18], [-0.45, 1.52], [-0.10, 1.62],
    [1.30, 1.64], [1.85, 1.50], [2.35, 1.08], [2.70, 0.98], [3.40, 0.88], [3.72, 0.74], [3.80, 0.50],
])
_BOTTOM_Z = 0.20
_BELT_Z = 1.02  # window line


def _top_z(x: np.ndarray) -> np.ndarray:
    return np.interp(x, _TOP[:, 0], _TOP[:, 1])


def _half_width(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    w = np.where(z < _BELT_Z, HALF_W, HALF_W - (z - _BELT_Z) / (1.64 - _BELT_Z) * 0.30)  # tumblehome
    taper = np.clip(np.minimum(x - X_REAR, X_FRONT - x) / 0.35, 0, 1)  # rounded nose/tail in plan view
    return w * (0.82 + 0.18 * np.sqrt(taper))


def _wheel_hit(x, y, z):
    out = np.zeros_like(x, dtype=bool)
    for xc in (0.0, WHEELBASE):
        r = np.hypot(x - xc, z - 0.36)
        out |= (r < 0.36) & (np.abs(y) > 0.70) & (np.abs(y) < 0.98)
    return out


def build_ego_car(voxel: float = 0.03, sky=(0.62, 0.72, 0.86), ground=(0.40, 0.40, 0.41),
                  paint=(0.56, 0.57, 0.60)) -> dict[str, np.ndarray]:
    """Surface Gaussians of the car: xyz (ego frame), rgb, radius."""
    xs = np.arange(X_REAR - 0.05, X_FRONT + 0.05, voxel)
    ys = np.arange(-HALF_W - 0.05, HALF_W + 0.05, voxel)
    zs = np.arange(0.0, 1.70, voxel)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    body = (Z > _BOTTOM_Z) & (Z < _top_z(X)) & (np.abs(Y) < _half_width(X, Z)) & (X > X_REAR) & (X < X_FRONT)
    # wheel arches cut out of the body, wheels added back
    for xc in (0.0, WHEELBASE):
        body &= ~((np.hypot(X - xc, Z - 0.36) < 0.44) & (np.abs(Y) > 0.66))
    wheel = _wheel_hit(X, Y, Z)
    solid = body | wheel

    # surface = solid voxels with an empty 6-neighbour
    pad = np.pad(solid, 1)
    inner = pad[2:, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, :-2, 1:-1] \
        & pad[1:-1, 1:-1, 2:] & pad[1:-1, 1:-1, :-2]
    surf = solid & ~inner
    # normals from the occupancy gradient (smoothed)
    occ = gaussian_filter(pad.astype(np.float32), sigma=2.0)  # smooth normals (no voxel staircase shading)
    gx = occ[2:, 1:-1, 1:-1] - occ[:-2, 1:-1, 1:-1]
    gy = occ[1:-1, 2:, 1:-1] - occ[1:-1, :-2, 1:-1]
    gz = occ[1:-1, 1:-1, 2:] - occ[1:-1, 1:-1, :-2]
    n = -np.stack([gx[surf], gy[surf], gz[surf]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6

    x, y, z = X[surf], Y[surf], Z[surf]
    sky, ground, paint = np.array(sky), np.array(ground), np.array(paint)
    up = np.clip(n[:, 2], -1, 1)[:, None]
    env = np.where(up > 0, sky * up + (sky * 0.6 + ground * 0.4) * (1 - up), ground * (-up) + (sky * 0.6 + ground * 0.4) * (1 + up))
    sun = np.clip(n @ np.array([0.3, 0.4, 0.86]), 0, 1)[:, None]
    rgb = paint * (0.45 + 0.45 * sun) * 0.75 + env * 0.30  # diffuse + mirror-ish environment term

    is_wheel = wheel[surf] & ~body[surf]
    glass = (~is_wheel) & (z > _BELT_Z + 0.04) & (z < _top_z(x) - 0.04) \
        & ~((x > 1.15) & (x < 1.30)) & ~((x > -0.35) & (x < -0.2) & (np.abs(y) > 0.5))  # B/C pillars
    glass |= (~is_wheel) & (n[:, 2] > 0.25) & (x > 1.85) & (x < 2.38) & (z > _BELT_Z)  # windshield
    glass |= (~is_wheel) & (x < -0.55) & (z > 1.08) & (z < 1.48)  # rear window
    roof_glass = (~is_wheel) & (n[:, 2] > 0.8) & (x > -0.1) & (x < 1.8) & (np.abs(y) < 0.55)
    glass |= roof_glass
    rgb[glass] = np.array([0.05, 0.06, 0.08]) + env[glass] * 0.22
    tire = is_wheel & (np.hypot(x - np.where(x > 1.4, WHEELBASE, 0.0), z - 0.36) > 0.24)
    rim = is_wheel & ~tire & (np.abs(y) > 0.9)
    rgb[is_wheel] = 0.05
    rgb[rim] = np.array([0.62, 0.63, 0.66])
    tail = (~is_wheel) & (x < -0.9) & (z > 0.84) & (z < 0.98)
    rgb[tail] = np.array([0.75, 0.05, 0.06])
    head = (~is_wheel) & (x > 3.55) & (z > 0.66) & (z < 0.78) & (np.abs(y) > 0.45)
    rgb[head] = np.array([0.95, 0.95, 0.92])

    # contact shadow on the road
    sx, sy = np.meshgrid(np.arange(X_REAR - 0.25, X_FRONT + 0.25, voxel * 2), np.arange(-1.15, 1.15, voxel * 2), indexing="ij")
    e = ((sx - 1.41) / 2.75) ** 2 + (sy / 1.15) ** 2
    m = e < 1
    shadow_xyz = np.stack([sx[m], sy[m], np.full(m.sum(), 0.015)], 1)
    shadow_rgb = np.repeat(ground[None] * (0.25 + 0.5 * e[m][:, None]), 1, 0)

    xyz = np.concatenate([np.stack([x, y, z], 1), shadow_xyz])
    rgb = np.concatenate([np.clip(rgb, 0, 1), shadow_rgb])
    radius = np.concatenate([np.full(len(x), voxel * 0.9), np.full(len(shadow_xyz), voxel * 1.6)])
    return {"xyz": xyz.astype(np.float32), "rgb": rgb.astype(np.float32), "radius": radius.astype(np.float32)}
