"""Memory guard: a runaway allocation must kill this process, never the machine.

On the DGX Spark the GPU and the CPU share one 128 GB pool. When it runs out, the kernel's OOM killer does not get a
chance (GPU pages are pinned): the whole system freezes and needs a power cycle. Two layers:

  1. a hard cap on PyTorch's CUDA caching allocator (fraction of total memory): exceeding it raises a normal
     torch.OutOfMemoryError in this process;
  2. a watchdog thread that reads MemAvailable every 0.25 s and hard-exits the process (os._exit) when free system
     memory drops below a floor, covering CPU-side allocations and non-PyTorch GPU allocations.

Defaults: RV_GPU_MEM_FRAC=0.55 (about 66 GB), RV_MIN_FREE_GB=14. Installed by pick_device(), so every script has it.
"""

from __future__ import annotations

import os
import sys
import threading
import time

_installed = False


def _mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 1e9


def install(frac: float | None = None, min_free_gb: float | None = None) -> None:
    global _installed
    if _installed:
        return
    _installed = True
    frac = float(os.environ.get("RV_GPU_MEM_FRAC", 0.55)) if frac is None else frac
    min_free_gb = float(os.environ.get("RV_MIN_FREE_GB", 14)) if min_free_gb is None else min_free_gb
    try:
        import torch

        if torch.cuda.is_available() and frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(frac)
    except Exception as e:  # noqa: BLE001
        print(f"[memguard] could not cap the CUDA allocator: {e}", file=sys.stderr)
    if not os.path.exists("/proc/meminfo") or min_free_gb <= 0:
        return

    def watch() -> None:
        while True:
            avail = _mem_available_gb()
            if avail < min_free_gb:
                sys.stderr.write(f"\n[memguard] system memory nearly exhausted ({avail:.1f} GB free < {min_free_gb} GB): "
                                 f"killing pid {os.getpid()} to protect the machine\n")
                sys.stderr.flush()
                os._exit(137)
            time.sleep(0.25)

    threading.Thread(target=watch, name="memguard", daemon=True).start()
