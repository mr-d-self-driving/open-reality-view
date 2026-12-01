"""Device selection shared by all scripts: CUDA (DGX Spark / any NVIDIA GPU) > MPS (Apple Silicon) > CPU."""

from __future__ import annotations

import torch


def pick_device() -> torch.device:
    from rv.runtime.memguard import install

    install()  # runaway allocations kill this process, not the (unified-memory) machine
    from rv.runtime.thermal import start as thermal_start

    thermal_start()  # pause when hot, stop before the thermal power-off
    import os as _os

    torch.set_num_threads(int(_os.environ.get("RV_CPU_THREADS", 6)))  # less CPU heat (board sensors run hot)
    forced = _os.environ.get("RV_DEVICE")  # cpu | mps | cuda: override the automatic choice
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        # NO TF32 for matmuls: geometry is in city coordinates (~km from the origin) and TF32's 10-bit mantissa
        # gives ~0.8 m projection error at 4 km (scrambled map, vertical-strip renders). Networks get speed from
        # bf16/fp16 autocast instead. TF32 convolutions (cuDNN) are only used by networks, so they stay on.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # autotune conv kernels for fixed input sizes
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
