"""Argoverse 2 Sensor log index and raw readers.

This module knows the on-disk layout. It does NOT enforce causality: runtime code must go through
`rv.data.harness.ReplayHarness`, which wraps these readers behind a clock.

Layout (verified 23 Nov 2026 on val/d5fa4d54-74ba-369c-a758-636441ad7f07):
  sensors/cameras/<cam>/<timestamp_ns>.jpg
  sensors/lidar/<timestamp_ns>.feather
  calibration/intrinsics.feather            sensor_name, fx_px, fy_px, cx_px, cy_px, k1, k2, k3, width_px, height_px
  calibration/egovehicle_SE3_sensor.feather sensor_name, qw, qx, qy, qz, tx_m, ty_m, tz_m
  city_SE3_egovehicle.feather               timestamp_ns, qw, qx, qy, qz, tx_m, ty_m, tz_m   (~200 Hz)
  annotations.feather                       3D cuboids in the ego frame at lidar timestamps (10 Hz)
Camera frames follow the OpenCV convention (x right, y down, z forward).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rv.geometry.se3 import PoseTrack, make_se3, quat_to_rot

RING_CAMERAS = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)

_REDUCED_FLAGS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


@dataclass(frozen=True)
class CameraCalib:
    K: np.ndarray  # 3x3 at full resolution
    dist: np.ndarray  # k1, k2, k3 (radial)
    width: int
    height: int
    T_ego_cam: np.ndarray  # 4x4, camera -> ego


class AV2Log:
    def __init__(self, log_path: str | Path, cameras: tuple[str, ...] = RING_CAMERAS):
        self.path = Path(log_path).expanduser()
        if not (self.path / "sensors" / "cameras").is_dir():
            raise FileNotFoundError(f"not an AV2 sensor log: {self.path}")
        self.log_id = self.path.name
        self.cameras = tuple(cameras)

        self.cam_ts: dict[str, np.ndarray] = {}
        for cam in self.cameras:
            files = (self.path / "sensors" / "cameras" / cam).glob("*.jpg")
            self.cam_ts[cam] = np.sort(np.array([int(f.stem) for f in files], dtype=np.int64))
            if len(self.cam_ts[cam]) == 0:
                raise FileNotFoundError(f"no frames for camera {cam}")

        lidar_dir = self.path / "sensors" / "lidar"
        self.lidar_ts = np.sort(np.array([int(f.stem) for f in lidar_dir.glob("*.feather")], dtype=np.int64))

        self.calib = self._load_calib()
        poses = pd.read_feather(self.path / "city_SE3_egovehicle.feather")
        self.ego_poses = PoseTrack(
            poses.timestamp_ns.values, poses[["qw", "qx", "qy", "qz"]].values, poses[["tx_m", "ty_m", "tz_m"]].values
        )
        ann = self.path / "annotations.feather"
        self.annotations = pd.read_feather(ann) if ann.exists() else None

    def _load_calib(self) -> dict[str, CameraCalib]:
        intr = pd.read_feather(self.path / "calibration" / "intrinsics.feather").set_index("sensor_name")
        extr = pd.read_feather(self.path / "calibration" / "egovehicle_SE3_sensor.feather").set_index("sensor_name")
        out = {}
        for cam in self.cameras:
            i, e = intr.loc[cam], extr.loc[cam]
            K = np.array([[i.fx_px, 0, i.cx_px], [0, i.fy_px, i.cy_px], [0, 0, 1]], dtype=np.float64)
            T = make_se3(quat_to_rot(e[["qw", "qx", "qy", "qz"]].values.astype(np.float64)), e[["tx_m", "ty_m", "tz_m"]].values.astype(np.float64))
            out[cam] = CameraCalib(K, np.array([i.k1, i.k2, i.k3]), int(i.width_px), int(i.height_px), T)
        return out

    def image_path(self, cam: str, ts_ns: int) -> Path:
        return self.path / "sensors" / "cameras" / cam / f"{ts_ns}.jpg"

    def read_image(self, cam: str, ts_ns: int, scale: int = 1) -> np.ndarray:
        """Decode an image as HxWx3 uint8 RGB, optionally downscaled by 2/4/8 inside the JPEG decoder."""
        img = cv2.imread(str(self.image_path(cam, ts_ns)), _REDUCED_FLAGS[scale])
        if img is None:
            raise IOError(f"failed to read {self.image_path(cam, ts_ns)}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def scaled_K(self, cam: str, width: int, height: int) -> np.ndarray:
        c = self.calib[cam]
        K = c.K.copy()
        K[0] *= width / c.width
        K[1] *= height / c.height
        return K

    def read_lidar(self, ts_ns: int) -> pd.DataFrame:
        """Points (x, y, z, intensity, ...) in the ego frame at the sweep timestamp."""
        return pd.read_feather(self.path / "sensors" / "lidar" / f"{ts_ns}.feather")
