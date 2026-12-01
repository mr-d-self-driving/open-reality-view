"""Tesla ego yaw must turn the same way as the camera sees: at t~11 s the car turns LEFT (front-camera far scene
flows right), so the ego yaw (counter-clockwise positive) must increase there."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path("~/rv_data/tesla_fsd").expanduser()
if not ROOT.exists():
    ROOT = Path("~/data/tesla_fsd").expanduser()


@pytest.mark.skipif(not ROOT.exists(), reason="needs the Tesla dataset")
def test_left_turn_is_positive_yaw():
    from rv.data.tesla_log import TeslaLog
    from rv.geometry.se3 import quat_to_rot

    log = TeslaLog(ROOT)
    ts = log.ego_poses.ts
    t0 = ts[0] + int(10.0e9)
    t1 = ts[0] + int(12.0e9)

    def yaw(t):
        R = log.ego_poses.interp(t)[:3, :3]
        return np.arctan2(R[1, 0], R[0, 0])

    assert yaw(t1) - yaw(t0) > np.deg2rad(20)
