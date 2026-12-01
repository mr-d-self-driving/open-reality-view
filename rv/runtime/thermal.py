"""Thermal governor: sustained full load must never reach the DGX Spark's thermal power-off.

Three hard freezes on 24 Nov happened under sustained GPU load with the GPU T.Limit margin near 0 (slowdown at -2 C,
shutdown at -5 C) and the ACPI board sensors at 89-95 C; memory was fine. There is no power cap without root, so the
duty cycle is lowered instead:

  * a background thread samples `nvidia-smi temperature.gpu.tlimit` (C of headroom below the GPU's limit) and the
    hottest ACPI zone every second;
  * `wait_cool()` (called once per tick by the render loops) blocks while it is hot: margin < pause_margin or board
    > pause_board, until margin >= resume_margin and board <= resume_board;
  * emergency: margin < kill_margin or board > kill_board -> the process exits (os._exit) before the hardware trips.

Env: RV_THERMAL=0 disables it. Every pause is logged with its length (shown in metrics as 'thermal_wait').
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import threading
import time

_state = {"margin": 99.0, "board": 0.0, "gpu": 0.0, "t": 0.0}
_started = False
# the external supervisor (scripts/thermal_supervisor.py, SIGSTOP at 87 C) is the main guard; in-process only a
# last resort just below the power-off point
CFG = dict(pause_margin=10.0, resume_margin=18.0, pause_board=85.0, resume_board=79.0, kill_margin=3.0, kill_board=96.0)


def _board() -> float:
    best = 0.0
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            best = max(best, int(open(z).read()) / 1000)
        except (OSError, ValueError):
            pass
    return best


def _sample() -> None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,temperature.gpu.tlimit",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        g, m = (float(x) for x in out.strip().split(",")[:2])
        _state["gpu"], _state["margin"] = g, m
    except Exception:  # noqa: BLE001
        pass
    _state["board"] = _board()
    _state["t"] = time.time()


def start() -> None:
    global _started
    if _started or os.environ.get("RV_THERMAL", "1") == "0":
        return
    _started = True

    def loop() -> None:
        while True:
            _sample()
            if _state["margin"] < CFG["kill_margin"] or _state["board"] > CFG["kill_board"]:
                sys.stderr.write(f"\n[thermal] EMERGENCY: GPU margin {_state['margin']:.0f} C, board {_state['board']:.0f} C: "
                                 f"stopping pid {os.getpid()} before the hardware powers off\n")
                sys.stderr.flush()
                os._exit(143)
            time.sleep(1.0)

    _sample()
    threading.Thread(target=loop, name="thermal", daemon=True).start()


def hot() -> bool:
    return _state["margin"] < CFG["pause_margin"] or _state["board"] > CFG["pause_board"]


def wait_cool(log=None) -> float:
    """Block while hot; returns seconds waited."""
    if not _started or not hot():
        return 0.0
    t0 = time.time()
    while _state["margin"] < CFG["resume_margin"] or _state["board"] > CFG["resume_board"]:
        time.sleep(0.5)
    dt = time.time() - t0
    if log is not None:
        log(f"[thermal] paused {dt:.1f} s to cool (GPU margin now {_state['margin']:.0f} C, board {_state['board']:.0f} C)")
    return dt


def status() -> dict:
    return dict(_state)


def ensure_headroom(min_margin: float = 25.0, max_board: float = 82.0, timeout_s: float = 120.0) -> float:
    """Call BEFORE a big GPU burst (DA3 Giant on 18 views heats the GPU ~12 C in ~2 s, and a queued burst cannot be
    paused): waits until the GPU limit margin >= min_margin and the board <= max_board. Returns seconds waited."""
    if not _started:
        return 0.0
    t0 = time.time()
    _sample()
    while (_state["margin"] < min_margin or _state["board"] > max_board) and time.time() - t0 < timeout_s:
        time.sleep(0.5)
        _sample()
    return time.time() - t0
