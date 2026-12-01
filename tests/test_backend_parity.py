"""The CUDA/CPU fallbacks must match the Metal kernels (so results on the DGX Spark equal the Mac)."""

import os
from pathlib import Path

import pytest
import torch

LOG = Path(os.environ.get("RV_TEST_LOG", "~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07")).expanduser()


@pytest.mark.skipif(not (torch.backends.mps.is_available() and LOG.exists()), reason="needs MPS + AV2 log")
def test_retexture_metal_matches_torch():
    from rv.compose.projective_texture import TextureViews, _retexture_torch, retexture
    from rv.data.harness import ReplayHarness
    from rv.geometry.camera import OrbitCamera, intrinsics_from_fov
    from rv.geometry.se3 import se3_inv
    from rv.splat.oracle import LidarOracleSource
    from rv.splat.raster_metal import render
    from rv.splat.stream_map import StreamingGaussianMap

    dev = torch.device("mps")
    h = ReplayHarness(LOG, realtime=False, decode_scale=2, max_ticks=21)
    src, gm = LidarOracleSource(h, dev, stride=4), StreamingGaussianMap(dev, voxel_m=0.1)
    for fs in h:
        u = src.update(fs)
        if u:
            gm.insert_static(u[0], u[3])
            last, t = fs, u[3]
    cam, W, H = OrbitCamera(), 320, 180
    K = torch.tensor(intrinsics_from_fov(W, H, 75), dtype=torch.float32, device=dev)
    Twc = last.T_world_ego_at_tick @ cam.T_ego_cam()
    g = gm.snapshot().gather(t)[0]
    o = render(g.xyz, g.rgb, g.radius, K, torch.tensor(se3_inv(Twc), dtype=torch.float32, device=dev), W, H, near=2.0)
    tv = TextureViews.from_map(last, g, dev)
    T = torch.tensor(Twc, dtype=torch.float32, device=dev)
    a, sa = retexture(o.rgb, o.depth, o.alpha, K, T, tv, float(last.T_world_ego_at_tick[2, 3]))
    b, sb = _retexture_torch(o.rgb, o.depth, o.alpha, K, T, tv, float(last.T_world_ego_at_tick[2, 3]), 25.0)
    assert (a - b).abs().mean().item() < 0.01
    assert (sa == sb).float().mean().item() > 0.99
