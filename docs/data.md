# Data

## Source datasets

| Dataset | Where | Size | License | Use |
| --- | --- | --- | --- | --- |
| Argoverse 2 Sensor, demo log `val/d5fa4d54-74ba-369c-a758-636441ad7f07` (Miami, 16 s, 63 vehicles + 74 pedestrians tracked) | public S3, `scripts/download_av2_log.sh` | 0.86 GB | non-commercial | demo/test clip (held out from all training) |
| Argoverse 2 Sensor train logs | public S3 | ~0.3-0.9 GB/log, streamed + deleted | non-commercial | training sets below |
| Tesla FSD drive 5 min | HF `cfahlgren1/tesla-fsd-drive-5min` | 1.8 GB | CC-BY-4.0 | camera-only target (`docs/tesla.md`) |

AV2 layout (verified): `sensors/cameras/<cam>/<ts>.jpg`, `sensors/lidar/<ts>.feather`, `calibration/*.feather`,
`city_SE3_egovehicle.feather` (~200 Hz poses), `annotations.feather` (3D cuboids at 10 Hz). The 7 ring cameras
fire staggered over one 50 ms cycle (skews 0-42.5 ms), hence `max_skew_ms: 55`.

## Generated training sets (local, rebuild with the scripts)

| Set | Script | Contents | Size |
| --- | --- | --- | --- |
| `~/data/rv_depth` | `scripts/prep_depth_dataset.py --n_logs 40` | 22,196 camera images (518 px) + sparse LiDAR depth + moving-object labels | 2.6 GB |
| `~/data/rv_painter` | `scripts/prep_painter_dataset.py --geometry oracle --n_logs 14` | 2,140 pairs: untextured held-out-camera render -> real photo (v1) | 0.5 GB |
| `~/data/rv_painter2` | same with photo texturing (current code) `--n_logs 40` | 6,120 pairs: photo-textured render (+real sky) -> real photo | 1.4 GB |

Painter pairs are self-supervised: one camera is held out, the scene is reconstructed from the others, the
reconstruction is rendered from the held-out camera's exact pose (textured only from the other cameras), and
paired with the photo that camera recorded. Pairs with < 55% render coverage are dropped; hood pixels are
masked from the loss. `--save_context` additionally stores the other cameras' frames + poses for the
AVM-style context painter.

## Licenses to watch

- AV2 is non-commercial (development only); for a monetized video use Tesla/own footage.
- Depth Anything V2 **Large** weights are CC-BY-NC; **Small** is Apache-2.0 (use for commercial output).
