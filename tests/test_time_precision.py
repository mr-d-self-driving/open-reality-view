"""Absolute timestamps (~3e8 s) must not be stored in float32 (32 s resolution): the map once culled 17 of 19 M
Gaussians at a float32 rounding step, and object poses were extrapolated with seconds of error."""

import torch

from rv.splat.stream_map import Gaussians, StreamingGaussianMap


def test_map_age_uses_float64():
    dev = torch.device("cpu")
    m = StreamingGaussianMap(dev, voxel_m=0.1, max_age_s=30.0)
    t0 = 315977170.0
    ijk = torch.stack(torch.meshgrid(torch.arange(10), torch.arange(10), torch.arange(10), indexing="ij"), -1).view(-1, 3)
    g = Gaussians(ijk.float() * 0.5 + 0.25, torch.rand(1000, 3), torch.full((1000,), 0.05))  # one point per voxel
    m.insert_static(g, t0)
    for k in range(1, 40):  # 0.5 s steps: nothing is older than 20 s, so nothing may be culled
        m.cull(torch.zeros(3), t0 + 0.5 * k)
    assert len(m.static) == 1000
    assert m.t_seen.dtype == torch.float64
