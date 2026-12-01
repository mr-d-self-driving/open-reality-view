# Tesla footage (cameras only)

Dataset: [`cfahlgren1/tesla-fsd-drive-5min`](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min),
CC-BY-4.0. Tesla Model Y HW4, FSD (Supervised), 5 continuous minutes, daylight/overcast, 0-63 mph.

| Camera | Resolution | Lens |
| --- | --- | --- |
| front | 2896x1876 | pinhole-like |
| left/right pillar, left/right repeater, back | 1448x938 | strong fisheye (round vignette) |

All 6 cameras share Tesla's 36 Hz `frame_seq_no` (same value = same moment). Telemetry per front frame:
speed, heading change, steering, pedals, acceleration. **No LiDAR, no calibration, no poses, no 3D boxes.**

## How we use it (`rv/data/tesla_log.py`)

- **Timestamps:** `t_ns = frame_seq_no * 1e9 / 36`; the harness ticks at 12 Hz (`rate_hz: 12`).
- **Ego poses:** planar dead reckoning from speed + heading change (5.75 km over the 5 minutes).
- **Decoding:** sequential per-camera `cv2.VideoCapture` readers (the harness asks in time order).
- **Fisheye:** undistorted on read into a pinhole view (OpenCV fisheye/equidistant model).
- **Calibration:** initial Model Y HW4 rig guess (`RIG`), then **self-calibration from the footage**
  (`rv/data/tesla_calib.py`):
  - *Focus of expansion* (used): on straight, fast driving the camera only translates, so feature-flow lines
    meet at the travel direction seen by the camera -> yaw/pitch. Results (`configs/tesla_calib_foe.json`):

    | camera | yaw (guess -> measured) | pitch |
    | --- | --- | --- |
    | front | 0 -> 1.1 | 3 -> 0.3 |
    | left / right pillar | +-60 -> 58.9 / -64.6 | ~10 down |
    | left / right repeater | +-140 -> 134.6 / -131.8 | ~4 down |
    | back | 180 -> 180.9 | 15 -> 25.3 |

    Forward cameras see expansion, rear-facing ones contraction (consistent). Pillar estimates are the least
    certain (9% inliers). Roll = 0, focal lengths still from the rig guess.
  - *Epipolar least squares* (experimental, not converged): fitting rotation + focal to known-motion epipolar
    constraints; first attempts hit bounds (front wrongly treated as fisheye, moving traffic, telemetry noise).
- **Depth (camera-only source, `rv/splat/camera_source.py`):** Depth Anything V2 relative depth per camera,
  made metric by a flat-road prior (known camera height + orientation give the depth where low rays hit the
  ground), plus **motion stereo** (`rv/encoder/motion_stereo.py`): plane sweep between the same camera at t
  and t-1 tick with the telemetry baseline, ZNCC cost, searched in a band around the AI-depth prior.
  Tested and currently **disabled**: it made results noisier on this footage (see results).
- Sky masked; ego car never re-textured; no moving-object labels yet (free-space carving cleans up).

## Results so far

| Run | What changed | Result |
| --- | --- | --- |
| `tesla_v1` (`docs/reference/tesla_v1_t12.jpg`) | first camera-only run | bad: sky as geometry, car re-textured, misaligned cameras |
| `tesla_v2` (`tesla_v2_t6.jpg`, `tesla_v1_vs_v2.jpg`) | FOE calibration, sky mask, own car excluded | road markings aligned; trees/ground still noisy |
| `tesla_v3` (`tesla_v2_vs_v3.jpg`) | + motion stereo | **worse** (noisier): 0.5 m baselines at low speed + wet, reflective road; stereo now off by default (`use_stereo`) |

## Known problems / next

1. AI depth is not frame-to-frame consistent without LiDAR -> scattered trees/ground. Next: temporal depth
   fusion in the map with distance-scaled tolerances; longer stereo baselines (k ticks adaptive to speed).
2. Focal lengths + fisheye distortion coefficients not yet estimated (straight-line / cross-camera overlap).
3. No moving-object detection on Tesla (no boxes): needs a camera-only detector/segmenter + tracking.
