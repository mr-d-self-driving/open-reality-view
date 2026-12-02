#!/usr/bin/env python
"""Export the full 3D map of a drive as a standard Gaussian-splat .ply (opens in common splat viewers and engines).

The map is written by `run_live.py --save_world DIR` as DIR/world_map.npz: every confirmed point of the static world,
including what left the live window while driving.

  python scripts/export_world.py --world ~/data/worlds/wynwood --out wynwood.ply [--voxel 0.05] [--recenter]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel", type=float, default=0.0, help="thin the map to one point per voxel of this size (m)")
    ap.add_argument("--recenter", action="store_true", help="move the map's centre to the origin (city coordinates are km away)")
    ap.add_argument("--opacity", type=float, default=0.95)
    a = ap.parse_args()
    d = Path(a.world).expanduser()
    f = d / "world_map.npz"
    m = np.load(f if f.exists() else d / "static.npz")
    xyz, rgb, rad = m["xyz"].astype(np.float64), m["rgb"], m["radius"].astype(np.float32)
    if a.voxel > 0:
        key = np.floor(xyz / a.voxel).astype(np.int64)
        _, idx = np.unique(key, axis=0, return_index=True)
        xyz, rgb, rad = xyz[idx], rgb[idx], np.maximum(rad[idx], a.voxel * 0.6)
    if a.recenter:
        xyz = xyz - np.median(xyz, axis=0)
    n = len(xyz)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    out = np.zeros(n, dtype=[(k, "<f4") for k in names])
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    col = (rgb.astype(np.float32) / 255.0 - 0.5) / SH_C0
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = col[:, 0], col[:, 1], col[:, 2]
    out["opacity"] = np.log(a.opacity / (1 - a.opacity))
    s = np.log(np.clip(rad, 1e-3, None))
    out["scale_0"] = out["scale_1"] = out["scale_2"] = s
    out["rot_0"] = 1.0
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(Path(a.out).expanduser(), "wb") as fh:
        fh.write(head.encode())
        fh.write(out.tobytes())
    ext = xyz.max(0) - xyz.min(0)
    print(f"{n} Gaussians, extent {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} m -> {a.out} ({n * 68 / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
