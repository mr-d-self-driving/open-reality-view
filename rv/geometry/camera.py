"""Virtual camera: intrinsics from FOV, look-at, chase/top-down presets relative to the ego car.

Conventions: ego frame x forward, y left, z up (AV2). Camera frame OpenCV (x right, y down, z forward).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rv.geometry.se3 import make_se3


def intrinsics_from_fov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    fx = 0.5 * width / np.tan(np.deg2rad(hfov_deg) / 2)
    return np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1]], dtype=np.float64)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """4x4 camera -> parent transform for a camera at `eye` looking at `target`."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:  # looking straight along `up`
        x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return make_se3(np.stack([x, y, z], axis=1), eye)


@dataclass
class OrbitCamera:
    """Chase cam orbiting the ego car. azimuth 0 = directly behind, positive = towards the left side."""

    distance: float = 12.0
    height: float = 5.5
    azimuth_deg: float = 0.0
    look_ahead: float = 10.0
    hfov_deg: float = 75.0
    top_down: bool = False

    def T_ego_cam(self) -> np.ndarray:
        if self.top_down:
            eye = np.array([2.0, 0.0, 35.0])
            return look_at(eye, np.array([2.0, 0.0, 0.0]), up=np.array([1.0, 0.0, 0.0]))
        a = np.deg2rad(self.azimuth_deg)
        eye = np.array([-self.distance * np.cos(a), -self.distance * np.sin(a), self.height])
        target = np.array([self.look_ahead * np.cos(a), self.look_ahead * np.sin(a), 0.5])
        return look_at(eye, target)

    def handle_key(self, key: int) -> bool:
        """OpenCV key codes. Returns True if the key was consumed."""
        k = chr(key) if 0 <= key < 256 else ""
        if k == "a":
            self.azimuth_deg -= 10
        elif k == "d":
            self.azimuth_deg += 10
        elif k == "w":
            self.height = min(self.height + 1.0, 40.0)
        elif k == "s":
            self.height = max(self.height - 1.0, 0.5)
        elif k == "z":
            self.distance = max(self.distance - 1.0, 3.0)
        elif k == "x":
            self.distance = min(self.distance + 1.0, 60.0)
        elif k == "t":
            self.top_down = not self.top_down
        elif k == "r":
            self.__init__(hfov_deg=self.hfov_deg)
        else:
            return False
        return True
