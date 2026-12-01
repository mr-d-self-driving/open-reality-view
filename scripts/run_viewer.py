#!/usr/bin/env python
"""Phase 0: replay an AV2 log live through the ReplayHarness and show all ring cameras in a grid.

  python scripts/run_viewer.py --config configs/phase0.yaml            # window, real speed
  python scripts/run_viewer.py --config configs/phase0.yaml --headless  # record mp4 + metrics only
Keys: q / Esc quits.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rv.data.harness import ReplayHarness  # noqa: E402
from rv.runtime.profiler import Profiler  # noqa: E402
from rv.runtime.run_dir import load_config, make_run_dir, write_metrics  # noqa: E402
from rv.viz.grid_viewer import GridViewer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--log_path")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--rate_hz", type=float)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no_record", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, {"log_path": args.log_path, "speed": args.speed, "rate_hz": args.rate_hz})
    run = make_run_dir("phase0_viewer", cfg)
    log = logging.getLogger("viewer")

    h = ReplayHarness(
        cfg["log_path"],
        rate_hz=cfg.get("rate_hz"),
        realtime=cfg.get("realtime", True),
        max_skew_ms=cfg.get("max_skew_ms", 55.0),
        decode_scale=cfg.get("decode_scale", 4),
        speed=cfg.get("speed", 1.0),
    )
    log.info(f"log {h.log_id}: {h.num_ticks} ticks, {h.duration_s:.1f} s, native {h.native_rate_hz:.2f} Hz, ticking at {h.tick_rate_hz:.2f} Hz")

    viewer = GridViewer(cfg.get("cell_w", 480), cfg.get("cell_h", 362))
    prof = Profiler()
    writer = None
    if not args.no_record:
        writer = cv2.VideoWriter(str(run / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), h.tick_rate_hz * h.speed, viewer.size)
    if not args.headless:
        cv2.namedWindow("reality-view", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("reality-view", *viewer.size)

    t0_ns, tick_wall, last_wall = None, [], None
    lidar = boxes = None
    for fs in h:
        now = time.perf_counter()
        if last_wall is not None:
            tick_wall.append(now - last_wall)
        last_wall = now
        t0_ns = t0_ns or fs.tick_ts_ns
        prof.add("decode", fs.decode_ms)
        with prof.stage("lidar+boxes"):
            if cfg.get("show_bev", True):
                lid, ann = h.latest_lidar(), h.latest_annotations()
                lidar = lid[1] if lid else None
                boxes = ann[1] if ann else None
        hud = {
            "num_ticks": h.num_ticks,
            "fps": 1.0 / np.mean(tick_wall[-30:]) if tick_wall else 0.0,
            "target_hz": h.tick_rate_hz * h.speed,
            "dropped": h.stats.ticks_dropped,
            "stages": {k: prof.recent(k) for k in ("decode", "lidar+boxes", "compose", "display")},
        }
        with prof.stage("compose"):
            frame = viewer.render(fs, t0_ns, hud, lidar, boxes)
        with prof.stage("display"):
            if writer is not None:
                for _ in range(1 + fs.dropped_before):  # keep the video on the real-time clock
                    writer.write(frame)
            if not args.headless:
                cv2.imshow("reality-view", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        prof.add("tick_total", (time.perf_counter() - now) * 1e3 + fs.decode_ms)

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    h.close()

    metrics = {
        "log_id": h.log_id,
        "native_rate_hz": h.native_rate_hz,
        "tick_rate_hz": h.tick_rate_hz,
        "speed": h.speed,
        "achieved_rate_hz": float(1.0 / np.mean(tick_wall)) if tick_wall else 0.0,
        "harness": h.stats.summary(),
        "latency_ms": prof.summary(),
        "causality": {"max_read_ns": h.clock.max_read_ns, "last_tick_ns": h.clock.now_ns, "violations": 0},
    }
    write_metrics(run, metrics)
    log.info(f"achieved {metrics['achieved_rate_hz']:.2f} Hz, dropped {h.stats.ticks_dropped}/{h.stats.ticks_total}")
    for k, v in metrics["latency_ms"].items():
        log.info(f"  {k:<12s} p50 {v['p50']:6.1f}  p95 {v['p95']:6.1f}  max {v['max']:6.1f} ms")
    log.info(f"run dir: {run}")


if __name__ == "__main__":
    main()
