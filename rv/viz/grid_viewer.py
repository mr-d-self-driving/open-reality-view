"""Multi-camera grid view laid out like the car, with per-camera timestamps/skew and a HUD.

  front_left | front_center | front_right
  side_left  |     HUD      | side_right
  rear_left  |  BEV (lidar) | rear_right
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from rv.data.harness import FrameSet
from rv.geometry.se3 import quat_to_rot

LAYOUT = [
    ["ring_front_left", "ring_front_center", "ring_front_right"],
    ["ring_side_left", "__hud__", "ring_side_right"],
    ["ring_rear_left", "__bev__", "ring_rear_right"],
]

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, ACCENT, WARN = (240, 240, 240), (150, 150, 150), (255, 190, 60), (60, 80, 255)  # BGR


def _text(img, s, org, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Letterbox into w x h (front center is portrait)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    out = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y : y + nh, x : x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


class GridViewer:
    def __init__(self, cell_w: int = 480, cell_h: int = 362, bev_range_m: float = 50.0):
        self.cw, self.ch = cell_w, cell_h
        self.bev_range = bev_range_m

    @property
    def size(self) -> tuple[int, int]:
        return 3 * self.cw, 3 * self.ch

    def _bev(self, lidar: pd.DataFrame | None, boxes: pd.DataFrame | None) -> np.ndarray:
        w, h = self.cw, self.ch
        img = np.full((h, w, 3), 18, np.uint8)
        s = (h / 2) / self.bev_range  # px per metre; ego at centre, +x (forward) is up

        def to_px(x, y):
            return (w / 2 - y * s).astype(np.int32), (h / 2 - x * s).astype(np.int32)

        for r in (10, 20, 30, 40):
            cv2.circle(img, (w // 2, h // 2), int(r * s), (40, 40, 40), 1, cv2.LINE_AA)
        if lidar is not None:
            p = lidar[(lidar.z > -1.0) & (lidar.z < 3.0)]
            u, v = to_px(p.x.values, p.y.values)
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            z = np.clip((p.z.values[ok] + 1.0) / 4.0, 0, 1)
            img[v[ok], u[ok]] = np.stack([255 * z, 160 + 0 * z, 255 * (1 - z)], 1).astype(np.uint8)
        if boxes is not None and len(boxes):
            R = quat_to_rot(boxes[["qw", "qx", "qy", "qz"]].values)
            for b, Rb in zip(boxes.itertuples(), R):
                c = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [b.length_m / 2, b.width_m / 2]
                xy = c @ Rb[:2, :2].T + [b.tx_m, b.ty_m]
                u, v = to_px(xy[:, 0], xy[:, 1])
                ped = b.category in ("PEDESTRIAN", "BICYCLIST", "WHEELCHAIR", "STROLLER")
                cv2.polylines(img, [np.stack([u, v], 1)], True, (80, 220, 80) if ped else ACCENT, 1, cv2.LINE_AA)
        cv2.rectangle(img, (w // 2 - 4, h // 2 - 9), (w // 2 + 4, h // 2 + 9), WHITE, -1)
        _text(img, f"BEV lidar + boxes  ({self.bev_range:.0f} m)", (8, 18), 0.45, GREY)
        return img

    def _hud(self, fs: FrameSet, t0_ns: int, hud: dict) -> np.ndarray:
        img = np.full((self.ch, self.cw, 3), 12, np.uint8)
        _text(img, "REALITY VIEW  /  phase 0", (14, 30), 0.65, ACCENT, 2)
        lines = [
            f"tick      {fs.tick_idx:4d} / {hud.get('num_ticks', 0)}",
            f"t         {(fs.tick_ts_ns - t0_ns) / 1e9:6.2f} s",
            f"rate      {hud.get('fps', 0):5.1f} Hz  (target {hud.get('target_hz', 0):.0f})",
            f"dropped   {hud.get('dropped', 0)}",
            f"missing   {','.join(c.replace('ring_', '') for c in fs.missing) or '-'}",
            "",
            "latency (ms, mean of last 60)",
        ] + [f"  {k:<12s}{v:6.1f}" for k, v in hud.get("stages", {}).items()]
        for i, s in enumerate(lines):
            _text(img, s, (14, 62 + 22 * i), 0.5, WARN if s.startswith("dropped") and hud.get("dropped") else WHITE)
        return img

    def render(self, fs: FrameSet, t0_ns: int, hud: dict, lidar=None, boxes=None) -> np.ndarray:
        rows = []
        for row in LAYOUT:
            cells = []
            for cam in row:
                if cam == "__hud__":
                    cells.append(self._hud(fs, t0_ns, hud))
                elif cam == "__bev__":
                    cells.append(self._bev(lidar, boxes))
                elif cam in fs.images:
                    c = _fit(cv2.cvtColor(fs.images[cam], cv2.COLOR_RGB2BGR), self.cw, self.ch)
                    _text(c, cam.replace("ring_", ""), (8, 20), 0.55, ACCENT, 1)
                    _text(c, f"ts {(fs.image_ts_ns[cam] - t0_ns) / 1e9:6.3f}s  skew {fs.skew_ms[cam]:4.1f}ms", (8, self.ch - 10), 0.45)
                    cells.append(c)
                else:
                    c = np.zeros((self.ch, self.cw, 3), np.uint8)
                    _text(c, f"{cam.replace('ring_', '')}: no frame", (8, 20), 0.55, WARN)
                    cells.append(c)
            rows.append(np.hstack(cells))
        return np.vstack(rows)
