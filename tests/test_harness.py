import os
from pathlib import Path

import numpy as np
import pytest

from rv.data.harness import FutureFrameAccess, ReplayHarness
from rv.geometry.se3 import PoseTrack, se3_inv, transform_points

LOG = Path(os.environ.get("RV_TEST_LOG", "~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07")).expanduser()
needs_log = pytest.mark.skipif(not LOG.exists(), reason=f"AV2 log not found at {LOG}")


def test_pose_interp_ignores_samples_after_horizon():
    ts = np.array([0, 10, 20, 30])
    q = np.tile([1.0, 0, 0, 0], (4, 1))
    t = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [500, 0, 0]], dtype=float)  # last sample is "poisoned"
    track = PoseTrack(ts, q, t)
    # horizon 20: querying 25 must extrapolate from samples <= 20 (constant velocity), never see x=500
    assert track.interp(25, horizon_ns=20)[0, 3] == pytest.approx(2.5)
    assert track.interp(15, horizon_ns=20)[0, 3] == pytest.approx(1.5)


@needs_log
def test_full_run_is_causal():
    h = ReplayHarness(LOG, realtime=False, decode_scale=8)
    n = 0
    for fs in h:
        assert h.clock.max_read_ns <= fs.tick_ts_ns
        for cam, ts in fs.image_ts_ns.items():
            assert ts <= fs.tick_ts_ns
            assert fs.skew_ms[cam] <= 55.0
        h.latest_lidar()
        h.latest_annotations()
        assert h.clock.max_read_ns <= fs.tick_ts_ns
        n += 1
    assert n == h.num_ticks
    assert h.stats.ticks_dropped == 0
    assert sum(h.stats.missing_frames.values()) <= len(h.cameras)  # only possible on the very first tick
    h.close()


@needs_log
def test_future_access_raises():
    h = ReplayHarness(LOG, realtime=False, decode_scale=8, max_ticks=3)
    it = iter(h)
    fs = next(it)
    cam = "ring_side_left"
    future = int(h._log.cam_ts[cam][-1])
    with pytest.raises(FutureFrameAccess):
        h.read_image(cam, future)
    with pytest.raises(FutureFrameAccess):
        h.ego_pose(fs.tick_ts_ns + 1)
    h.close()


@needs_log
def test_rate_subsampling():
    h = ReplayHarness(LOG, rate_hz=10, realtime=False, decode_scale=8)
    assert h.tick_rate_hz == pytest.approx(10, abs=0.5)
    assert h.num_ticks == pytest.approx(len(h._log.cam_ts["ring_front_center"]) / 2, abs=2)


@needs_log
def test_realtime_drops_ticks_when_consumer_is_slow():
    import time

    h = ReplayHarness(LOG, realtime=True, decode_scale=8, max_ticks=40, speed=2.0)
    for _ in h:
        time.sleep(0.06)  # consumer slower than the 25 ms tick period at 2x speed
    s = h.stats
    assert s.ticks_dropped > 0
    assert s.ticks_delivered + s.ticks_dropped == s.ticks_total
    h.close()


@needs_log
def test_lidar_projects_into_cameras():
    """Sanity check of calibration conventions (OpenCV camera frame, camera->ego extrinsics)."""
    h = ReplayHarness(LOG, realtime=False, decode_scale=4, max_ticks=5)
    fs = list(h)[-1]  # the first camera ticks precede the first lidar sweep
    _, pts = h.latest_lidar()
    xyz = pts[["x", "y", "z"]].values
    for cam in h.cameras:
        img = fs.images[cam]
        p = transform_points(se3_inv(fs.T_ego_cam[cam]), xyz)
        p = p[p[:, 2] > 1.0]
        uv = p @ fs.K[cam].T
        uv = uv[:, :2] / uv[:, 2:]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        assert inside.sum() > 1000, f"{cam}: only {inside.sum()} lidar points project into the image"
    h.close()
