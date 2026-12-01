"""EXPERIMENTAL (not converged yet, 23 Nov 2026): self-calibration of the Tesla rig from the car's own motion.

For each camera: match features between frames t and t+k of the SAME camera (raw fisheye images). The
car's motion between them is known from telemetry (speed, heading change), so every match must satisfy
the epipolar constraint of that known motion. That constraint depends on the camera's mounting rotation
(yaw, pitch, roll) and its fisheye focal length -> fit those by robust least squares over many matches.

Camera model: OpenCV fisheye (equidistant), principal point at the image centre, k1..k4 = 0 initially.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from rv.data.tesla_log import RIG, TeslaLog, _rot_ypr


def _raw_frame(log: TeslaLog, cam: str, seq: int) -> np.ndarray:
    f = log.frames[cam]
    row = f.iloc[int(np.searchsorted(f.frame_seq_no.values, seq))]
    cap = cv2.VideoCapture(str(log.path / "videos" / row.clip_id / f"{cam}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame_index))
    ok, img = cap.read()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if ok else None


def collect_matches(log: TeslaLog, cam: str, seqs: list[int], k: int = 4, max_per_pair: int = 400):
    """Matches (pixels in frame t, pixels in frame t+k) plus the ego motion T_e(t)^-1 T_e(t+k)."""
    sift = cv2.SIFT_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    out = []
    for s in seqs:
        a, b = _raw_frame(log, cam, s), _raw_frame(log, cam, s + k)
        if a is None or b is None:
            continue
        ka, da = sift.detectAndCompute(a, None)
        kb, db = sift.detectAndCompute(b, None)
        if da is None or db is None:
            continue
        good = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
        if len(good) < 30:
            continue
        pa = np.float32([ka[m.queryIdx].pt for m in good])
        pb = np.float32([kb[m.trainIdx].pt for m in good])
        move = np.linalg.norm(pa - pb, axis=1) > 2.0  # static-scene points that actually moved (parallax)
        pa, pb = pa[move][:max_per_pair], pb[move][:max_per_pair]
        ta, tb = s * 1e9 / 36, (s + k) * 1e9 / 36
        T_rel = np.linalg.inv(log.ego_poses.interp(int(ta))) @ log.ego_poses.interp(int(tb))
        out.append((pa, pb, T_rel))
    return out


def _rays(px: np.ndarray, f: float, W: int, H: int) -> np.ndarray:
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    n = cv2.fisheye.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), K, np.zeros(4)).reshape(-1, 2)
    r = np.concatenate([n, np.ones((len(n), 1))], 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def calibrate_camera(log: TeslaLog, cam: str, matches, W: int, H: int):
    pos, yaw0, pitch0, hfov0, fisheye = RIG[cam]
    f0 = (W / 2) / np.deg2rad(hfov0 / 2) if fisheye else 0.5 * W / np.tan(np.deg2rad(hfov0) / 2)
    p_cam = np.array(pos, float)

    def residuals(x):
        yaw, pitch, roll, logf = x
        R = _rot_ypr(yaw, pitch, roll)
        f = f0 * np.exp(logf)
        res = []
        for pa, pb, T in matches:
            ra = _rays(pa, f, W, H) @ R.T  # ego-frame rays at time a
            rb = _rays(pb, f, W, H) @ R.T  # ego-frame rays at time b (ego frame of b)
            # camera centres: c_a = p_cam in ego_a; c_b = T (p_cam) expressed in ego_a
            Re, te = T[:3, :3], T[:3, 3]
            t = Re @ p_cam + te - p_cam
            tn = t / (np.linalg.norm(t) + 1e-9)
            rb_a = rb @ Re.T
            # coplanarity of (ra, rb_a, t): normalised triple product ~ angular epipolar error
            n = np.cross(ra, rb_a)
            # angular epipolar error converted to pixels (x f): otherwise a longer focal length trivially
            # shrinks all angles and the fit "zooms in" instead of finding the true calibration
            res.append(f * (n @ tn) / (np.linalg.norm(n, axis=1) + 1e-9))
        return np.concatenate(res)

    x0 = np.array([yaw0, pitch0, 0.0, 0.0])
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=2.0,
                        bounds=([yaw0 - 25, pitch0 - 20, -15, -0.6], [yaw0 + 25, pitch0 + 20, 15, 0.6]))
    r0, r1 = np.median(np.abs(residuals(x0))), np.median(np.abs(sol.fun))
    yaw, pitch, roll, logf = sol.x
    return {"yaw": yaw, "pitch": pitch, "roll": roll, "f": f0 * np.exp(logf), "f0": f0,
            "median_err_before": r0, "median_err_after": r1, "n": len(sol.fun)}


# ---------------------------------------------------------------------------------------------------------
# Focus-of-expansion calibration (robust): on straight driving the camera only translates along ego +x,
# so match flow lines intersect at the FOE = travel direction seen by the camera -> camera yaw/pitch.
# ---------------------------------------------------------------------------------------------------------

def straight_segments(log: TeslaLog, min_speed: float = 10.0, max_yaw_rate_dps: float = 0.5, k: int = 4) -> list[int]:
    t = log.telemetry
    yaw = t.heading_change_deg.values
    rate = np.abs(np.gradient(yaw)) * 36.0
    ok = (t.vehicle_speed_mps.values > min_speed) & (rate < max_yaw_rate_dps)
    return list(t.frame_seq_no.values[ok])


def foe_from_matches(pa: np.ndarray, pb: np.ndarray, iters: int = 800, thresh_deg: float = 1.0):
    """RANSAC intersection of flow lines (pa -> pb, undistorted normalised coords). Returns (foe, inlier frac, sign)
    where sign = +1 if points move away from the FOE (expansion), -1 if towards it (contraction)."""
    rng = np.random.default_rng(0)
    lines = np.cross(np.c_[pa, np.ones(len(pa))], np.c_[pb, np.ones(len(pb))])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True) + 1e-12
    best, best_in = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(lines), 2, replace=False)
        p = np.cross(lines[i], lines[j])
        if abs(p[2]) < 1e-9:
            continue
        p = p / p[2]
        d = np.abs(lines @ p)  # point-line distance in normalised units ~ angle
        inl = d < np.tan(np.deg2rad(thresh_deg))
        if inl.sum() > best_in:
            best_in, best = inl.sum(), inl
    A = lines[best]
    _, _, vt = np.linalg.svd(A)
    foe = vt[-1] / vt[-1][2]
    sign = np.sign(np.median(np.linalg.norm(pb - foe[:2], axis=1) - np.linalg.norm(pa - foe[:2], axis=1)))
    return foe[:2], best_in / len(lines), sign


def calibrate_foe(log: TeslaLog, cam: str, n_pairs: int = 30, k: int = 4) -> dict:
    pos, yaw0, pitch0, hfov0, fisheye = RIG[cam]
    W, H = log.calib[cam].width, log.calib[cam].height
    f = (W / 2) / np.deg2rad(hfov0 / 2) if fisheye else 0.5 * W / np.tan(np.deg2rad(hfov0) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    seqs = straight_segments(log, k=k)
    seqs = seqs[:: max(1, len(seqs) // n_pairs)][:n_pairs]
    matches = collect_matches(log, cam, seqs, k=k)
    pa = np.concatenate([m[0] for m in matches])
    pb = np.concatenate([m[1] for m in matches])

    def norm(px):
        if fisheye:
            return cv2.fisheye.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), K, np.zeros(4)).reshape(-1, 2)
        return (px - K[:2, 2]) / f

    foe, frac, sign = foe_from_matches(norm(pa), norm(pb))
    d = np.array([foe[0], foe[1], 1.0]) * sign  # direction of travel in camera coords (expansion = forward)
    d /= np.linalg.norm(d)
    # solve yaw/pitch so that the camera's rotation maps ego +x onto d (roll kept 0)
    from scipy.optimize import minimize

    def cost(x):
        R = _rot_ypr(x[0], x[1], 0.0)  # cam -> ego
        return 1 - (R @ d) @ np.array([1.0, 0, 0])

    sol = minimize(cost, [yaw0, pitch0], method="Nelder-Mead")
    return {"yaw": float(sol.x[0]), "pitch": float(sol.x[1]), "yaw_guess": yaw0, "pitch_guess": pitch0,
            "inlier_frac": float(frac), "n_matches": int(len(pa)), "foe_norm": foe.tolist(), "expansion": float(sign)}
