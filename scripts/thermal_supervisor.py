#!/usr/bin/env python3
"""External thermal supervisor for long GPU jobs on the DGX Spark (no root needed).

The board (ACPI) sensors can jump from ~80 C to 93 C within one render tick, faster than the in-process governor
(which only pauses between ticks) can react; the machine powers off around 95 C. This supervisor samples every 0.5 s
and freezes every matching job process with SIGSTOP when hot, SIGCONT once cooled. GPU work already queued finishes
and the chip idles; nothing is lost. Last resort: SIGKILL if a frozen job's machine still heats past `kill_c`.

  setsid nohup python3 scripts/thermal_supervisor.py &      # watches run_live.py / test_stab.py / train_*.py
"""

from __future__ import annotations

import glob
import os
import signal
import subprocess
import sys
import time

STOP_C, RESUME_C, KILL_C = 85.0, 80.0, 96.5
GPU_STOP_MARGIN, GPU_RESUME_MARGIN = 12.0, 22.0
PATTERNS = ("scripts/run_live.py", "scripts/test_stab.py", "scripts/train_", "scripts/test_difix.py", "scripts/compare_", "scripts/build_", "streetnvs.infer", "data_processing.render")
LOG = os.path.expanduser("~/rv_data/stab_tests/thermal_supervisor.log")


def board() -> float:
    t = 0.0
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            t = max(t, int(open(z).read()) / 1000)
        except (OSError, ValueError):
            pass
    return t


def gpu_margin() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu.tlimit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
        return float(out.strip().split("\n")[0])
    except Exception:  # noqa: BLE001
        return 99.0


def jobs() -> list[int]:
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            argv = open(d + "/cmdline", "rb").read().decode(errors="ignore").split("\0")
        except OSError:
            continue
        # only real python processes running one of the job scripts (never the shells / greps that mention them)
        if len(argv) >= 2 and os.path.basename(argv[0]).startswith("python") and \
                any(a_.startswith(p) for a_ in argv[1:3] for p in PATTERNS):
            out.append(int(d.split("/")[-1]))
    return out


def log(msg: str) -> None:
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def main() -> None:
    frozen: set[int] = set()
    t_stop = 0.0
    margin, last_m = 99.0, 0.0
    log("supervisor started")
    while True:
        b = board()
        if time.time() - last_m > 0.5:
            margin, last_m = gpu_margin(), time.time()
        hot = b >= STOP_C or margin <= GPU_STOP_MARGIN
        cool = b <= RESUME_C and margin >= GPU_RESUME_MARGIN
        if hot and set(jobs()) - frozen:  # freeze every running job (also ones resumed while others still wait)
            newly = set(jobs()) - frozen
            frozen |= newly
            for p in newly:
                try:
                    os.kill(p, signal.SIGSTOP)
                except ProcessLookupError:
                    pass
            if frozen:
                t_stop = time.time()
                log(f"FREEZE {sorted(frozen)} board {b:.1f} C gpu margin {margin:.0f} C")
        elif frozen and cool:
            # staggered resume: two jobs restarting their queued GPU / CPU work at the same instant heated the board
            # from 78 to 95.5 C in 6 s (24 Nov 14:04) -> one job now, the next one on a later cool check (>= 8 s)
            p = sorted(frozen)[0]
            try:
                os.kill(p, signal.SIGCONT)
            except ProcessLookupError:
                pass
            frozen.discard(p)
            log(f"resume {p} after {time.time() - t_stop:.1f} s (board {b:.1f} C), still frozen {sorted(frozen)}")
            if frozen:
                time.sleep(8.0)
        if b >= KILL_C:
            for p in jobs():
                try:
                    os.kill(p, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            log(f"KILL all jobs: board {b:.1f} C")
            frozen = set()
        time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())
