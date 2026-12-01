"""SE(3) helpers: 4x4 homogeneous transforms, quaternions (w, x, y, z), pose interpolation."""

from __future__ import annotations

import numpy as np


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternion [w, x, y, z] -> (..., 3, 3) rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )
    return R.reshape(q.shape[:-1] + (3, 3))


def make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    return make_se3(Rt, -(Rt @ t[..., None])[..., 0])


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 T to (N, 3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def quat_slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    """Spherical interpolation between unit quaternions; a may be outside [0, 1] (extrapolation)."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(theta)
    return (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / s


class PoseTrack:
    """Time-stamped poses (quaternion + translation) with slerp/lerp interpolation.

    `interp(ts, horizon_ns)` only uses samples with timestamp <= horizon_ns. If ts lies past the last
    usable sample it extrapolates at constant velocity from the last two samples, so callers can stay
    strictly causal (a real car has odometry up to "now", never beyond).
    """

    def __init__(self, ts_ns: np.ndarray, quat_wxyz: np.ndarray, trans: np.ndarray):
        order = np.argsort(ts_ns)
        self.ts = np.asarray(ts_ns, dtype=np.int64)[order]
        self.q = np.asarray(quat_wxyz, dtype=np.float64)[order]
        self.t = np.asarray(trans, dtype=np.float64)[order]

    def interp(self, ts_ns: int, horizon_ns: int | None = None) -> np.ndarray:
        n = len(self.ts) if horizon_ns is None else int(np.searchsorted(self.ts, horizon_ns, side="right"))
        if n == 0:
            raise ValueError("no pose samples at or before the horizon")
        if n == 1:
            return make_se3(quat_to_rot(self.q[0]), self.t[0])
        i = int(np.searchsorted(self.ts[:n], ts_ns, side="right"))
        i0 = min(max(i - 1, 0), n - 2)  # bracket [i0, i0+1]; clamps to the last pair -> extrapolation
        t0, t1 = self.ts[i0], self.ts[i0 + 1]
        a = (ts_ns - t0) / max(t1 - t0, 1)
        q = quat_slerp(self.q[i0], self.q[i0 + 1], a)
        t = self.t[i0] + a * (self.t[i0 + 1] - self.t[i0])
        return make_se3(quat_to_rot(q), t)
