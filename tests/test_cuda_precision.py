"""Geometry lives in city coordinates (km from the origin): matmuls must stay full fp32 on CUDA (no TF32).
TF32 was on once and gave ~0.8 m projection error at 4 km (scrambled map, vertical-strip renders)."""

import pytest
import torch

from rv.runtime.device import pick_device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_no_tf32_projection_error():
    dev = pick_device()
    assert not torch.backends.cuda.matmul.allow_tf32
    x = torch.tensor([[4123.37, 2981.61, 12.4]], device=dev).repeat(4096, 1) + torch.randn(4096, 3, device=dev)
    T = torch.eye(3, device=dev)
    assert (x @ T.T - x).abs().max().item() < 1e-3
