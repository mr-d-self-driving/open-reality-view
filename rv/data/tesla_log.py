"""Tesla dashcam log (cfahlgren1/tesla-fsd-drive-5min layout): 6 cameras, 36 Hz shared frame counter,
telemetry (speed, heading change). No LiDAR, no calibration, no poses: cameras only.

Exposes the same surface as AV2Log (cam_ts, calib, ego_poses, read_image, lidar_ts, annotations) so the
ReplayHarness and the rest of the pipeline run on it unchanged.

  - Timestamps: t_ns = frame_seq_no * 1e9 / 36 (cameras sharing frame_seq_no were captured together).
  - Ego poses: planar dead reckoning from vehicle_speed_mps and heading_change_deg (refine with visual
    odometry later). Ego frame: x forward, y left, z up (AV2 convention), origin under the rear axle.
  - Calibration: approximate Model Y HW4 rig (mount positions/orientations) + per-camera lens model.
    Fisheye cameras are undistorted on read into a pinhole view (calib.K describes the undistorted image).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rv.geometry.se3 import PoseTrack, make_se3

FPS = 36.0
TESLA_CAMERAS = ("front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back")


@dataclass(frozen=True)
class TeslaCalib:
    K: np.ndarray  # pinhole intrinsics of the (undistorted) delivered image
    dist: np.ndarray
    width: int
    height: int
    T_ego_cam: np.ndarray
    fisheye: bool
    K_raw: np.ndarray  # fisheye intrinsics of the raw image (if fisheye)
    D_raw: np.ndarray  # fisheye k1..k4


def _rot_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Camera (OpenCV: x right, y down, z fwd) -> ego (x fwd, y left, z up), looking along yaw/pitch."""
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # cam z -> ego x, cam x -> -ego y, cam y -> -ego z
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])  # +pitch = look down
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx @ base


# Initial Model Y HW4 rig guess: (x, y, z) metres in ego frame, yaw/pitch degrees, lens hfov (deg), fisheye.
# To be refined by self-calibration on the footage.
RIG = {
    "front": ((1.75, 0.0, 1.45), 0.0, 3.0, 75.0, False),
    "left_pillar": ((0.90, 0.90, 1.15), 60.0, 3.0, 110.0, True),
    "right_pillar": ((0.90, -0.90, 1.15), -60.0, 3.0, 110.0, True),
    "left_repeater": ((2.55, 0.97, 0.95), 140.0, 5.0, 110.0, True),
    "right_repeater": ((2.55, -0.97, 0.95), -140.0, 5.0, 110.0, True),
    "back": ((-1.05, 0.0, 0.95), 180.0, 15.0, 130.0, True),
}


class TeslaLog:
    def __init__(self, root: str | Path, cameras: tuple[str, ...] = TESLA_CAMERAS, out_scale: float = 1.0):
        self.path = Path(root).expanduser()
        self.log_id = "tesla_fsd_drive_5min"
        self.cameras = tuple(cameras)
        meta = [json.loads(l) for l in open(self.path / "videos" / "metadata.jsonl")]
        frames = pd.read_parquet(self.path / "data" / "camera_frames.parquet")
        self.frames = {c: frames[frames.camera == c].sort_values("frame_seq_no").reset_index(drop=True) for c in self.cameras}
        self.cam_ts = {c: (self.frames[c].frame_seq_no.values * (1e9 / FPS)).astype(np.int64) for c in self.cameras}
        self.lidar_ts = np.zeros(0, np.int64)
        self.annotations = None
        self.meta = {(m["clip_id"], m["camera"]): m for m in meta}
        self.out_scale = out_scale
        self.calib = {c: self._make_calib(c) for c in self.cameras}
        self._undist: dict[str, tuple] = {}
        self._caps: dict[str, tuple] = {}  # cam -> (clip_id, cv2.VideoCapture, next frame index)

        tel = pd.read_parquet(self.path / "data" / "telemetry.parquet").sort_values("frame_seq_no")
        ts = (tel.frame_seq_no.values * (1e9 / FPS)).astype(np.int64)
        v = np.clip(tel.vehicle_speed_mps.values, 0, None)
        # heading_change_deg is a compass-style cumulative heading (clockwise positive: turning left makes it more
        # negative, verified against the front camera's optical flow at t = 11 s). Our ego frame is z-up, yaw
        # counter-clockwise positive, so the sign must flip (it was mirrored before: every turn went the wrong way).
        yaw = -np.deg2rad(tel.heading_change_deg.values)
        dt = np.diff(ts, prepend=ts[0]) / 1e9
        x = np.cumsum(v * np.cos(yaw) * dt)
        y = np.cumsum(v * np.sin(yaw) * dt)
        q = np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], 1)
        self.ego_poses = PoseTrack(ts, q, np.stack([x, y, np.zeros_like(x)], 1))
        self.telemetry = tel

    def _make_calib(self, cam: str) -> TeslaCalib:
        m = next(v for (clip, c), v in self.meta.items() if c == cam)
        W, H = int(m["width"] * self.out_scale), int(m["height"] * self.out_scale)
        (pos, yaw, pitch, hfov, fisheye) = RIG[cam]
        cfg_dir = Path(__file__).resolve().parents[2] / "configs"
        rig_file = cfg_dir / "tesla_rig_hw4.json"
        calib_file = cfg_dir / "tesla_calib_foe.json"
        if rig_file.exists():  # measured HW4 rig (footage-fitted BA): lens FOV, mount position + direction
            r = json.load(open(rig_file))[cam]
            pos, yaw, pitch, hfov, fisheye = r["pos"], r["yaw"], r["pitch"], r["hfov"], r["fisheye"]
        elif calib_file.exists():  # fallback: our focus-of-expansion yaw/pitch (focal lengths were guessed)
            fc = json.load(open(calib_file)).get(cam)
            if fc:
                yaw, pitch = fc["yaw"], fc["pitch"]
        T = make_se3(_rot_ypr(yaw, pitch), np.array(pos, float))
        f = 0.5 * W / np.tan(np.deg2rad(min(hfov, 110.0)) / 2)  # undistorted pinhole view (cap the FOV)
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        if fisheye:  # equidistant model: r = f_raw * theta, image circle ~ hfov across the width
            f_raw = (W / 2) / np.deg2rad(hfov / 2)
            K_raw = np.array([[f_raw, 0, W / 2], [0, f_raw, H / 2], [0, 0, 1]])
            D = np.zeros(4)
        else:
            K_raw, D = K.copy(), np.zeros(4)
        return TeslaCalib(K, np.zeros(3), W, H, T, fisheye, K_raw, D)

    def _undistort(self, cam: str, img: np.ndarray) -> np.ndarray:
        c = self.calib[cam]
        if not c.fisheye:
            return img
        if cam not in self._undist:
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(c.K_raw, c.D_raw, np.eye(3), c.K, (c.width, c.height), cv2.CV_16SC2)
            self._undist[cam] = (m1, m2)
        m1, m2 = self._undist[cam]
        return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def read_image(self, cam: str, ts_ns: int, scale: int = 1) -> np.ndarray:
        """Frame at ts_ns (exact frame_seq_no) as RGB, undistorted to the pinhole calib, optionally downscaled."""
        f = self.frames[cam]
        seq = int(round(ts_ns * FPS / 1e9))
        row = f.iloc[int(np.searchsorted(f.frame_seq_no.values, seq))]
        clip, fi = row.clip_id, int(row.frame_index)
        cur = self._caps.get(cam)
        if cur is None or cur[0] != clip or fi < cur[2] or fi - cur[2] > 90:
            cap = cv2.VideoCapture(str(self.path / "videos" / clip / f"{cam}.mp4"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            cur = (clip, cap, fi)
        clip_, cap, nxt = cur
        while nxt < fi:  # sequential reads are cheap; the harness asks in time order
            cap.grab()
            nxt += 1
        ok, img = cap.read()
        self._caps[cam] = (clip_, cap, fi + 1)
        if not ok:
            raise IOError(f"cannot read {clip}/{cam} frame {fi}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.out_scale != 1.0:
            img = cv2.resize(img, (self.calib[cam].width, self.calib[cam].height), interpolation=cv2.INTER_AREA)
        img = self._undistort(cam, img)
        if scale > 1:
            img = cv2.resize(img, (img.shape[1] // scale, img.shape[0] // scale), interpolation=cv2.INTER_AREA)
        return img

    def scaled_K(self, cam: str, width: int, height: int) -> np.ndarray:
        c = self.calib[cam]
        K = c.K.copy()
        K[0] *= width / c.width
        K[1] *= height / c.height
        return K
