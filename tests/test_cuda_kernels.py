"""The CUDA kernels (rv/cuda_kernels.py, ports of the Metal kernels) must match the PyTorch fallbacks."""

import os
from pathlib import Path

import pytest
import torch

LOG = Path(os.environ.get("RV_TEST_LOG", "~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07")).expanduser()


@pytest.fixture(scope="module")
def scene():
    from rv import cuda_kernels
    from rv.data.harness import ReplayHarness
    from rv.runtime.device import pick_device
    from rv.splat.oracle import LidarOracleSource
    from rv.splat.stream_map import StreamingGaussianMap

    if not torch.cuda.is_available() or not LOG.exists():
        pytest.skip("needs CUDA + AV2 log")
    dev = pick_device()
    if not cuda_kernels.available(dev):
        pytest.fail("CUDA kernels failed to compile")
    h = ReplayHarness(LOG, realtime=False, decode_scale=2, max_ticks=21)
    src, gm = LidarOracleSource(h, dev, stride=4), StreamingGaussianMap(dev, voxel_m=0.1)
    for fs in h:
        u = src.update(fs)
        if u:
            gm.insert_static(u[0], u[3])
            last, t = fs, u[3]
    return dev, last, gm.snapshot().gather(t)[0]


def _view(dev, last):
    from rv.geometry.camera import OrbitCamera, intrinsics_from_fov
    from rv.geometry.se3 import se3_inv

    W, H = 320, 180
    K = torch.tensor(intrinsics_from_fov(W, H, 75), dtype=torch.float32, device=dev)
    Twc = last.T_world_ego_at_tick @ OrbitCamera().T_ego_cam()
    return W, H, K, Twc, torch.tensor(se3_inv(Twc), dtype=torch.float32, device=dev)


def test_render_cuda_matches_torch(scene):
    from rv.splat import raster_torch
    from rv.splat.raster_metal import render

    dev, last, g = scene
    W, H, K, _, Tcw = _view(dev, last)
    a = render(g.xyz, g.rgb, g.radius, K, Tcw, W, H, near=2.0)
    b = raster_torch.render(g.xyz, g.rgb, g.radius, K, Tcw, W, H, near=2.0)
    assert a.alpha.mean() > 0.3  # the view is not empty
    assert (a.rgb - b.rgb).abs().mean().item() < 0.01
    fin = torch.isfinite(a.depth) & torch.isfinite(b.depth)
    assert (torch.isfinite(a.depth) == torch.isfinite(b.depth)).float().mean().item() > 0.99
    assert (a.depth[fin] - b.depth[fin]).abs().median().item() < 1e-3


def test_depth_multi_and_retexture_cuda_match_torch(scene, monkeypatch):
    from rv import cuda_kernels
    from rv.compose.projective_texture import TextureViews, _retexture_torch, retexture
    from rv.splat.raster_metal import render

    dev, last, g = scene
    W, H, K, Twc, Tcw = _view(dev, last)
    o = render(g.xyz, g.rgb, g.radius, K, Tcw, W, H, near=2.0)
    tv = TextureViews.from_map(last, g, dev)  # CUDA depth_multi
    monkeypatch.setattr(cuda_kernels, "available", lambda d: False)
    tv_ref = TextureViews.from_map(last, g, dev)  # PyTorch depth_multi
    monkeypatch.undo()
    assert ((tv.depth > 0) == (tv_ref.depth > 0)).float().mean().item() > 0.99
    both = (tv.depth > 0) & (tv_ref.depth > 0)
    assert (tv.depth[both] - tv_ref.depth[both]).abs().median().item() < 1e-3
    T = torch.tensor(Twc, dtype=torch.float32, device=dev)
    gz = float(last.T_world_ego_at_tick[2, 3])
    a, sa, oa = retexture(o.rgb, o.depth, o.alpha, K, T, tv, gz, return_observed=True)
    b, sb, ob = _retexture_torch(o.rgb, o.depth, o.alpha, K, T, tv, gz, 25.0, with_obs=True)
    assert oa.mean() > 0.3
    assert (a - b).abs().mean().item() < 0.01
    assert (sa == sb).float().mean().item() > 0.99
    assert (oa == ob).float().mean().item() > 0.99
