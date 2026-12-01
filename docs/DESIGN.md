# Design guide

> Written on 23 November 2026, before any code existed. It describes the **target** design (a camera-only, real-time
> system) and the research it builds on. What the code does today is in [`ARCHITECTURE.md`](ARCHITECTURE.md) and
> [`STATUS.md`](STATUS.md); several parts of this plan are not built yet. External facts in this guide (package
> names, dataset layouts, paper details) were researched on that date; verify them before relying on them.

---

## 1. Mission

Build our own version of Tesla's **Reality View** (FSD v15, Nov 2026): take a car's surround cameras as they stream in, and produce a **live, photorealistic, third-person "chase cam" view** of the car and its surroundings, including **moving cars and pedestrians**, rendered from a virtual camera that no physical camera occupies.

Targets:
- **DGX Spark** (NVIDIA GB10, 128 GB unified memory, ARM64, CUDA): full system at **18 Hz or more**, end-to-end latency **under ~200 ms**.
- **MacBook Pro (Apple Silicon)**: a lighter runtime port at **~10 Hz or more**.
- Training happens on the Spark, with rented cloud GPUs only if a run is too slow there.

We are not limited to open source. Use whatever research helps, and write custom implementations where that's better.

---

## 2. Background: what Tesla built and what we know

### 2.1 Elon Musk's explanation (X, 22 Nov 2026)

Paraphrased, point by point:
1. Tesla has had a near pixel-perfect **world model** since 2025, used for synthetic training data.
2. The in-car Reality View is a **much smaller version** of it: a **conditional mean-flow model**.
3. It's conditioned on the **recent sequence of Tesla Universal Vision Encoder (UVE) features**, the same features that feed the **3B model that produces driving actions**.
4. They **fork off the UVE features** and run a separate **~1B diffusion model**.
5. It **takes the previous Reality View output, adds noise, and denoises it into the current view.**
6. It outputs a **small video chunk: 8 images at 36 fps** at UI screen resolution.
7. This runs on **half of one TRIP accelerator** (Tesla AI4 chip), **every UVE frame at 18 Hz**, with the work **spread over 4 cycles**.
8. Latency is currently "a bit high". They can **interleave newer UVE features along the diffusion transformer layers** to cut **~35% of latency**.

What this means for us:
- The painter is a **generative video model**, not a classic renderer.
- **One-step generation** (mean flow) is how it fits a tiny compute budget.
- **Autoregressive on its own output** (previous frame + noise → current frame) gives temporal stability and cheap updates.
- **Chunked and pipelined** output: each 18 Hz tick produces ~220 ms of 36 fps video, with latency spread over several ticks.
- **Late feature injection** cuts latency.

### 2.2 Tesla's generative Gaussian splatting (ICCV 2025)

Ashok Elluswamy (Tesla AI) showed "Generative Gaussian Splatting": a network that produces 3D Gaussians from the car's camera videos in **~220 ms**, needs **no initialization**, **models dynamic objects**, generalizes across scenes, and can be **trained jointly with the end-to-end driving model**. Classic per-scene 3DGS takes tens of minutes and needs good initialization.
Source: https://x.com/aelluswamy/status/1981644831790379245

Elon called a description of Reality View as a "neural, Gaussian-splat digital twin" "pretty accurate", but his own post describes the diffusion painter. We use both ideas.

### 2.3 What the footage gives away (breakdown by a former generative-3D engineer)

- **Buildings and cars hold their shape** as the virtual camera moves, so there's a **real 3D representation underneath**, not 2D warping.
- **Window details keep changing, signs are gibberish, pedestrians are ghost-like.** The appearance is **generated**, not reconstructed.
- The likely approach is **feed-forward Gaussian splatting**: a network outputs millions of Gaussians in one shot (per-scene optimization is too slow when the scene changes every frame), and Gaussians are very fast to render from any viewpoint.
- **The ego car shows reflections of the generated world.** Cameras can't see their own car, so it's a **3D car model lit by the generated surroundings**.
- The core hard problem: generating a 3D world from 2D cameras in real time. Most other companies use LiDAR to avoid it.

### 2.4 How it looks (press)

A movable, photorealistic, full-motion view from a virtual camera just above and behind the car, with chevrons in the sky for upcoming turns, pins for planned parking spots, and tap-to-go navigation. Musk: "It's like GTA."
Sources: Gizmodo, Teslarati, Electric Vehicles (section 12).

### 2.5 Visual targets from real owner footage (frames reviewed 23 Nov 2026)

Frames pulled from two owner videos: "Tesla FSD v15.0.1 First Drive" (Folsom, CA, daytime; https://www.youtube.com/watch?v=K-1zLqfzyo8) and "Tesla FSD V15 Is Here" (New York, night; https://www.youtube.com/watch?v=7ABsJ-7mEos). What we must match:

| Observation | Target for us |
| --- | --- |
| Chase cam roughly 10 to 15 m behind and well above the car, pitched down, wide field of view. Reality View fills the whole center screen | Default virtual camera like this; output at UI resolution (at least 1280x720), not 512x288 |
| Freeway scene shows traffic far down the road, well past 100 m | Near-field splats are not enough: add a far-field layer (section 4.3 [C]) |
| Dense traffic: 20+ cars at once; close cars are crisp, correct type and color (white Model Y, pickup, SUVs), with plausible sides no camera saw | Dynamic objects need **persistent per-object memory** plus a generator that has learned vehicle shapes |
| Buildings, trees, lane markings, curbs and medians are photoreal and geometrically stable | Static layer + generator restyle; stable when the camera orbits |
| Night drive keeps the real low-light look (street lights, dark trees), not a daytime restyle | Appearance comes from the cameras; training data must include night and bad weather |
| Overlays: volumetric blue path ribbon, painted turn arrows, highlighted lane, floating chevrons near the destination, pins | Composited 3D overlays (section 4.3 [F]) |
| Live real-camera inset in a corner during maneuvers; a top-down view while reversing in a garage | Free camera presets (chase, top-down) + raw camera inset |
| Ego car is a clean grey Model Y with reflections | 3D model + cubemap lighting |

---

## 3. Non-negotiable requirements

1. **Causal and streaming.** The runtime only ever sees frames with timestamp ≤ now. No lookahead, no bidirectional smoothing, no per-scene optimization at runtime. Enforce this in code: the replay harness hands out frames one tick at a time, and any access to a future frame must raise an exception.
2. **Updates while processing.** Output frames appear continuously as input arrives, not after a clip finishes. The test is the **live replay harness** (section 6.4): play a recorded clip at real speed and show output live.
3. **Dynamic objects** move correctly, with no ghost trails, smearing, or frozen copies left behind.
4. **Free virtual camera.** Default is the chase cam (behind and above the ego car), but the camera pose must be adjustable live (orbit, height, distance).
5. **Latency and throughput are measured** per stage, every run, and shown in a HUD.
6. **Works on footage from any car**, given calibration. The final demo should also run on a real Tesla clip.
7. **Offline-only tools are allowed for training targets**, never in the runtime path. Example: per-scene 4DGS (OmniRe) to produce chase-cam pseudo-ground-truth.

---

## 4. System architecture

### 4.1 The idea in one paragraph

Each tick, a **feed-forward network** updates a persistent **4D Gaussian map** from the newest set of surround frames. The map is **rasterized from the virtual chase camera**. A **one-step generator** (MeanFlow, trained with Self Forcing) takes that splat render, vision features, and its **own previous output warped by ego motion and lightly noised**, and produces the final frames. Splats give geometric and motion consistency; the generator gives the polished look, fills holes, and stabilizes over time. A rendered **ego-car model and UI overlays** are composited on top.

Why hybrid instead of Tesla's pure feature-conditioned generator: Tesla can train a features-only painter because it has a huge internal world model to generate training targets for virtual viewpoints. We don't. Feeding our generator a splat render turns its job into "repair and restyle", which a ~200 to 400M model can learn from much less data. A features-only variant stays on the list as an experiment.

### 4.2 Runtime data flow (one tick)

```
 6-7 surround frames @ t  (live replay harness, timestamps <= now only)
        |
        +--> [A] Vision encoder (frozen ViT)  --> per-view feature maps F_t
        |                                            |
        +--> [B] Online 4D splat predictor  <--------+   (also gets F_{t-1}, ego pose delta)
                     |  new Gaussians G_t: xyz, scale, rot, opacity, color, velocity, static/dynamic
                     v
             [C] Streaming Gaussian map
                  - static layer: accumulated, voxel-deduplicated, aged out beyond ~100 m
                  - dynamic layer: replaced every tick (advected by velocity between ticks)
                     |
                     v
             [D] Rasterizer (gsplat on CUDA / Metal on Mac) from virtual camera pose P_v
                     |  RGB render R_t, alpha A_t, depth D_t
                     v
             [E] One-step generator (MeanFlow, Self Forcing)
                  inputs: R_t, A_t, D_t  +  F_t (cross-attn, injected late)  +  warp(prev_out, ego delta) + noise
                     |  2 to 8 output frames per tick (chunk)
                     v
             [F] Compositor: ego-car 3D model (lit by cubemap from map), chevrons, planned path, HUD
                     v
                  Display / video writer      ------> prev_out feeds back into [E] next tick
```

Offline only (training time):
```
 recorded clip --> [T] per-scene dynamic 4DGS teacher (OmniRe-style) --> chase-cam target videos + held-out-camera renders
```

### 4.3 Component specs

**[A] Vision encoder**
- Frozen pretrained ViT. Candidates: DINOv2 / DINOv3 (ViT-S or ViT-B), or the encoder of a 3D foundation model (VGGT-style). Pick by speed on the Spark; start with ViT-S/14 at ~518 px width.
- Batch all cameras in one forward pass. FP16 first, then FP8/FP4 where supported.
- Output: per-view patch features, cached for one tick (for temporal attention in [B]).

**[B] Online 4D splat predictor** (our main custom model, Phase 3)
- Inputs: images and features at t and t-1 for all cameras, calibration, ego pose delta.
- Architecture: features → cross-view attention (cameras share overlap) → temporal attention to t-1 → DPT-style upsampling head → per-pixel (or per-patch) Gaussian parameters:
  - depth along ray (metric), opacity, 3D scale, rotation (quaternion), color (RGB, SH degree 0 to start), **3D velocity**, static/dynamic logit.
- Gaussians are back-projected to world coordinates using calibration and ego pose.
- Losses (self-supervised where possible):
  - photometric (L1 + SSIM + LPIPS) on renders into **other cameras and the next timestep** (advect dynamic Gaussians with their velocity to t+1);
  - **LiDAR depth** supervision (Argoverse 2, Waymo and nuScenes all have LiDAR) for metric scale;
  - scene-flow consistency, and static/dynamic supervision from 3D box annotations where available;
  - opacity/scale regularizers.
- References for design: STORM (velocities via shared motion bases), DrivingScene (two consecutive surround frames, online), SLARM (incremental streaming), ReconDrive (VGGT features + 4DGS), DGGT (pose-free), DynStream (online, unposed).
- Budget: ~20 ms per tick on the Spark.

**[C] Streaming Gaussian map**
- Static layer: append static Gaussians each tick, deduplicate on a voxel grid (e.g. 10 to 20 cm), keep a confidence/age counter, drop anything beyond ~100 m from the ego car or older than N seconds without re-observation.
- Dynamic layer: never accumulated in world space. Replaced every tick; between ticks (for 36 fps output), advect by predicted velocity.
- **Per-object memory (needed to match Tesla's crisp cars):** track dynamic instances across ticks (2D instance masks + 3D association by position/velocity). For each track, accumulate Gaussians in the **object's own coordinate frame** (canonical space, like OmniRe's scene graph but online). As a car passes, the sides we have seen persist instead of vanishing when they go out of view. Drop a track after N seconds unseen. Pedestrians use a short memory only (they deform).
- **Far-field layer:** beyond the near-field window (~80 to 100 m), keep a coarse, low-density layer of large Gaussians out to ~300 m plus a sky dome, updated slowly. The generator handles detail out there. The freeway footage shows Tesla renders traffic well past 100 m.
- Cap total Gaussians (start at ~2M) and measure render time vs count.

**[D] Rasterizer**
- Spark: `gsplat` (nerfstudio-project/gsplat), CUDA. Must build on ARM64.
- Mac: a Metal Gaussian rasterizer (find a maintained one, or write a minimal compute-shader version; sorting + tile rasterization).
- Outputs RGB, alpha and depth at generator input resolution (start 512x288 or 640x360).

**[E] One-step generator** (Phase 4)
- Works in the latent space of a small, fast autoencoder (a tiny VAE in the style of TAESD-class decoders) so it can run at real time. Start at 512x288 RGB to iterate, but the Phase 5 target is UI resolution (at least 1280x720): either generate at 640x360 and use a fast learned upsampler in the decoder, or a higher-compression VAE.
- Backbone: a small DiT (~200 to 400M params), causal over time, with a rolling KV cache over recent frames (Self Forcing style).
- Conditioning:
  - splat render R_t, alpha, depth: encoded and concatenated channel-wise with the noisy latent;
  - previous output warped by ego motion (reproject with depth), then noised to a chosen level τ (this is Tesla's "previous generation + noise" trick);
  - vision features F_t through cross-attention, with the **newest features injected in later layers too** (Tesla's latency trick);
  - virtual camera pose embedding, following AVM's scheme (section 4.6): metric translation via RoPE, rotation as pixel-aligned camera rays, timestamps via sinusoidal encoding.
- Output: a chunk of K frames (start K=2, go to 8) per tick.
- Objective: **MeanFlow** (section 4.4), one network evaluation per chunk at inference.
- Training stages: (1) supervised on teacher chase-cam targets and real-camera targets; (2) **Self Forcing**: roll out on its own outputs during training so inference conditions match; (3) optional distillation from a bigger teacher generator.
- Train-time augmentation: randomly drop or corrupt the splat render (holes, blur) so it learns to fill disoccluded areas.

**[F] Compositor**
- Ego-car mesh rendered with PBR, lit by a small cubemap rendered from the Gaussian map around the car every few ticks (reflections like Tesla's).
- Chevrons for turns, planned path ribbon, parking pins: drawn as crisp 3D overlays after generation, never generated.
- HUD: per-stage latency, fps, Gaussian count, tick number, input timestamps.

### 4.4 MeanFlow in brief (verify against the paper)

Paper: Geng, Deng, Bai, Kolter, He. "Mean Flows for One-step Generative Modeling", NeurIPS 2025. https://arxiv.org/abs/2505.13447

- Flow path: z_t = (1 - t) x + t ε, instantaneous velocity v = ε - x.
- MeanFlow models the **average velocity** u(z_t, r, t) over [r, t] instead of the instantaneous one.
- Identity used for training: u(z_t, r, t) = v(z_t, t) - (t - r) · d/dt u(z_t, r, t), where the total derivative is computed with a Jacobian-vector product along (v, 0, 1).
- Loss: || u_θ(z_t, r, t) - stopgrad(u_tgt) ||², with u_tgt from the identity.
- One-step sampling: x = z_1 - u_θ(z_1, 0, 1).
- It needs no pretraining, distillation or curriculum. It reports FID 3.43 with one step on ImageNet 256.
- For us: condition u_θ on [E]'s inputs. Our "previous output + noise" start point means we can start the flow from an intermediate t (not pure noise), which is cheaper and more stable.

### 4.5 Self Forcing in brief

Paper: Huang, Li, He, Zhou, Shechtman. "Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion", NeurIPS 2025. https://arxiv.org/abs/2506.08009
- Train the autoregressive model on **its own generated previous frames** (not ground-truth context), with a video-level loss, few-step generation, stochastic gradient truncation and a **rolling KV cache**. Reports real-time streaming with sub-second latency on one GPU.
- Follow-up: Causal Forcing (https://arxiv.org/abs/2602.02214), with better distillation into causal students.

### 4.6 The 3D-free alternative: Autoregressive View Model (AVM)

Paper: Zhou, Rota Bulò, Rozumny, Zauss, Hedman, Keetha, Torr, Rupprecht, Vedaldi, Kontschieder (Meta + Oxford), "AVM: Generating a scene as a stream of views", arXiv 2611.23417. Project: https://autoregressive-view-model.github.io/main.html . The first author posted it on X as directly relevant to Tesla's Reality View.

What it does:
- **Pixel in, pixel out.** No point cloud, mesh, splats or per-scene fitting. Observed views sit in a shared context pool held as KV caches, and the model generates views for any queried camera.
- **N-in-1-out in-context model:** predicts flow-matching velocity for one target clip from N reference slots (images, video clips, or **synchronized multi-camera clips**).
- **Camera conditioning:** metric-scale poses; translation with RoPE, rotation as pixel-aligned rays; timestamps with sinusoidal encoding. They say this helps long camera translations.
- **Training recipe:** full-attention model first, then tuned into a **causal autoregressive model with sparse attention** (mix of teacher forcing and diffusion forcing), then **distilled with distribution-matching distillation + adversarial loss** to a few denoising steps per block. Distillation also reduces long-rollout drift.
- **Interactive:** generates short blocks autoregressively, so each block can follow a new camera query. Their demo replays recorded synchronized feeds along a camera path chosen after recording.
- **Not stated on the page:** code release, speed/hardware, block size, training data. No driving data mentioned. They note remaining visual artifacts. The author says an explicit 3D proxy can improve quality, but live visualization needs low latency.

How we use it:
- **Experiment track (Phase 4b):** an AVM-style generator conditioned directly on the synchronized surround cameras (via KV cache) + virtual camera query, with no splat input. Compare against our hybrid on quality, latency and stability. This is the closest public analogue to Tesla's features-only painter.
- **Borrow now:** their camera encoding (RoPE translation + ray rotation + timestamp encoding) and their training pipeline order (full attention → causal sparse attention → DMD + adversarial distillation) for our generator [E].

---

## 5. Hardware, latency budget and environments

### 5.1 Per-tick budget (targets, replace with measurements after Phase 1)

| Stage | Spark target | Mac target |
| --- | --- | --- |
| Decode frames + vision features | 10 ms | 20 ms |
| Online 4D splat update | 20 ms | 40 ms |
| Raster from virtual camera | 3 ms | 5 ms |
| One-step generator (chunk) | 20 ms | 50 ms |
| Total (pipelined) | fits 55 ms per tick (18 Hz) | ~10 Hz |

Pipeline stages across threads/CUDA streams so throughput holds the tick rate while latency is ~2 to 3 ticks.

### 5.2 DGX Spark setup notes
- ARM64 + CUDA. Expect some packages to need source builds (gsplat, some CUDA extensions). Document every fix in `docs/setup_spark.md`.
- Reference of someone running 3DGS on a Spark and hitting ARM64 pitfalls: https://dev.classmethod.jp/en/articles/dgx-spark-3dgs-digital-twin/
- Use a single conda/uv environment; pin versions in a lockfile.

### 5.3 Mac setup notes
- No CUDA. Runtime port via MLX or Core ML, Metal rasterizer. Training stays on the Spark.
- Keep model code framework-light so the runtime can be ported: plain PyTorch modules, no exotic custom ops in the generator.

---

## 6. Data

### 6.1 Start with ONE short clip

Get the entire live loop running on one ~15 to 20 s surround-camera clip before scaling anything.

### 6.2 Datasets

| Dataset | Cameras | What's included | Access | Use |
| --- | --- | --- | --- | --- |
| **Argoverse 2 Sensor** | 7 ring cameras (+2 stereo) | Timestamps, calibration, ego poses, LiDAR, 3D cuboids | Public S3 bucket, no login | **First clip (Phase 1)** |
| nuScenes (mini, then full) | 6 surround | Same, keyframes + sweeps | Free account, accept terms  | Benchmark used by DrivingScene, ReconDrive |
| Waymo Open | 5 | Same | Google login + license | Second test set; OmniRe's main benchmark |
| NATIX multi-camera | 4 or 6 | Calibration, GPS, 100 h | Gated Hugging Face | Training volume later |
| Model 3 rosbags (tfoldi) | 4 + LiDAR | GPS, IMU, CAN | Hugging Face | Real Tesla cameras |
| A TeslaCam clip | 6 on newer cars | No calibration/poses | Owner decrypts at dashcam.tesla.com | Final demo |

**Licenses:** Argoverse 2, nuScenes and Waymo are non-commercial. Fine for development. For the published (monetized) video, check terms or show results on our own or Tesla footage.

### 6.3 Pull one Argoverse 2 log (run on the Spark)

```bash
pip install s5cmd av2
mkdir -p ~/data/av2
s5cmd --no-sign-request ls "s3://argoverse/datasets/av2/sensor/val/" | head -20
# pick a LOG_ID with traffic and pedestrians, then:
s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/val/<LOG_ID>/*" ~/data/av2/<LOG_ID>/
```

Layout per log (verified 23 Nov 2026; ~1.1 GB per log, ~0.86 GB without stereo cams): `sensors/cameras/<cam_name>/<timestamp_ns>.jpg`, `sensors/lidar/<timestamp_ns>.feather`, `calibration/intrinsics.feather`, `calibration/egovehicle_SE3_sensor.feather`, `city_SE3_egovehicle.feather` (ego poses), `annotations.feather` (3D cuboids). Ring cameras: `ring_front_center` (portrait), `ring_front_left`, `ring_front_right`, `ring_side_left`, `ring_side_right`, `ring_rear_left`, `ring_rear_right`. Use the `av2` Python API where it helps.

### 6.4 Synchronization and the live replay harness

Cameras are triggered close together but **not at identical timestamps**. Rules:
- **Tick clock:** the reference camera (front center) defines ticks at its native rate (~20 Hz on AV2). We need ≥18 Hz.
- **Frame set at tick t:** for each other camera, take the **latest frame with timestamp ≤ t** (causal), and reject if older than `max_skew_ms`. Log the skew per camera.
  - *Verified 23 Nov 2026:* AV2 fires the 7 ring cameras **staggered over one 50 ms cycle** (fixed skews vs front center: front_left 12.5, rear_right 7.5, side_right 22.4, side_left 27.5, front_right 37.5, rear_left 42.5 ms). A 30 ms limit would reject two cameras every tick, so the default is **55 ms** (one period + margin). Per-image pose interpolation absorbs the skew.
- **Ego pose per image:** interpolate the ego pose at **each image's own timestamp** (not the tick time) so moving-car geometry lines up.
- **LiDAR** (training/eval only): latest sweep ≤ t, motion-compensated with ego poses.

`ReplayHarness` API (implement exactly this contract):
```python
class ReplayHarness:
    def __init__(self, log_path, rate_hz=None, realtime=True): ...
    def __iter__(self):  # yields FrameSet objects in time order
        ...
# FrameSet: tick_ts_ns, images{cam: HxWx3 uint8}, image_ts_ns{cam}, K{cam}, T_ego_cam{cam},
#           T_world_ego_at_image{cam}, T_world_ego_at_tick
```
- With `realtime=True` it sleeps to match wall-clock rate and **drops frames** if the system falls behind (like a real car would). Report dropped ticks.
- Any attempt to read data with timestamp > current tick raises `FutureFrameAccess`.
- A unit test proves no future access happens across a full run.

### 6.5 Calibrating Tesla footage (Phase 5)
- Six TeslaCam videos per clip (front, rear, left/right repeaters, left/right pillars on newer cars). HW4 front is 2896x1876 at 30 fps; others lower res.
- Recover intrinsics/extrinsics with a rig SfM (COLMAP rig mode or a modern alternative), or use a pose-free model (DGGT/DynStream style). An ISPRS 2026 paper did this for a Model 3 Highland and needed exhaustive matching in hard cases.

---

## 7. Repository layout

```
reality-view/
  docs/DESIGN.md            # this guide
  configs/                  # yaml configs per phase/experiment
  rv/
    data/                   # dataset loaders (av2, nuscenes, waymo, teslacam), ReplayHarness, sync
    geometry/               # cameras, poses, warping, unprojection
    encoder/                # [A]
    splat/                  # [B] predictor, [C] map, [D] rasterizer wrappers
    teacher/                # [T] offline 4DGS wrapper (OmniRe/drivestudio or custom)
    generator/              # [E] VAE, DiT, MeanFlow loss, Self Forcing trainer
    compose/                # [F] ego car, overlays, HUD
    runtime/                # pipeline, scheduler, CUDA streams, profiler
    viz/                    # viewer (rerun.io and/or OpenGL window), video writer
  scripts/                  # download, preprocess, train, eval, run_live
  tests/                    # unit + integration tests (causality, sync, latency)
  docs/                     # setup notes, results per phase, decisions log
```

Conventions: Python 3.11+, PyTorch, type hints, configs in yaml, every script has `--config`, results go to `runs/<date>_<name>/` with config, logs, metrics json, and a demo mp4.

---

## 8. Phases, tasks and test gates

### Phase 0: Environment and data (target: 1 to 2 days)
Tasks:
- Set up environments on the Spark (and a minimal one on the Mac). Build gsplat on ARM64.
- Download one AV2 log. Implement the AV2 loader, sync rules and `ReplayHarness`.
- Viewer: show all cameras in a grid live at real speed with timestamps and skews.

Gate:
- Harness replays the clip at real speed; per-camera skew logged; causality test passes.

### Phase 1: Live loop with a no-training baseline (target: ~1 week)
Goal: **a live, updating chase-cam view on day one**, even if it looks rough.
Tasks:
- Metric depth per camera per tick with a pretrained monocular metric-depth model (candidates: Depth Anything V2 metric variants, UniDepth, Metric3D v2; pick by speed and license).
- Instance segmentation (e.g. an Ultralytics YOLO segmentation model) to split vehicles/people (dynamic) from background (static). This must work on Tesla footage too, so don't rely on dataset boxes at runtime.
- Back-project subsampled pixels into isotropic Gaussians (color from pixel, scale from depth/focal).
- Static Gaussians go into the accumulating map ([C]); dynamic ones come from the current tick only.
- Rasterize from a chase cam (e.g. 6 m behind, 3 m above, looking forward and down). Keyboard/mouse to orbit live.
- HUD with per-stage latency. Record an mp4 with the 7 input cams + chase view side by side.

Tests and gate:
- Runs the full clip live at ≥18 Hz on the Spark, latency < 200 ms, causality test passes.
- Dynamic objects don't leave trails (visual check + a metric: in rendered views reprojected to real cameras, error inside moving-object boxes is not worse than background by more than a set margin).
- Write `docs/phase1_results.md` with measured per-stage numbers and update section 5.1.

### Phase 2: Offline teacher (target: ~1 week, parallel to Phase 3 prep)
Tasks:
- Run per-scene dynamic 4DGS on the clip. Start with OmniRe (code in the drivestudio repo, verify it supports AV2; otherwise convert the clip to a supported format such as Waymo/nuScenes style).
- Render: (a) held-out real camera for quality measurement, (b) chase-cam trajectories (several heights/distances/orbits) as generator targets.
- Then batch this over many clips (dozens to hundreds) to build the generator training set. Use cloud GPUs if needed.

Gate:
- Held-out-camera PSNR/SSIM/LPIPS clearly better than Phase 1; moving cars and pedestrians stay solid in chase-cam renders. Record numbers.

### Phase 3: Online 4D splat predictor (target: 2 to 4 weeks)
Tasks:
- Implement [B] per section 4.3. Train on AV2 (+ nuScenes/Waymo when available) with self-supervised photometric losses, LiDAR depth and flow consistency.
- Replace the Phase 1 depth+segmentation baseline in the live loop with [B]. Keep the baseline as a fallback config.
- Implement velocity advection for 36 fps between ticks.
- Implement per-object memory (tracked vehicles accumulate Gaussians in their own frame) and the far-field layer (section 4.3 [C]).
- Gate addition: a car that overtakes us keeps a complete, solid shape from the chase cam as it passes; traffic is visible past 100 m on a freeway clip.

Tests and gate:
- Live at ≥18 Hz with the full pipeline on the Spark.
- Held-out-camera quality within a few dB of the teacher; dynamic-region quality reported separately.
- No ghost trails over a full clip; static map stays stable (no drift visible over 20 s).

### Phase 4: One-step generator (target: 3 to 6 weeks)
Tasks:
- Train/choose the tiny VAE; build the DiT; implement the MeanFlow loss with JVP; add the warped-previous-output + noise conditioning.
- Stage 1: supervised on teacher chase-cam targets (and real-camera targets for real-view grounding).
- Stage 2: Self Forcing rollouts with rolling KV cache.
- Add late-layer feature injection; measure latency with and without it.
- Integrate into the live loop as [E]; chunk output K=2 → 8 frames; display at 36 fps.

Tests and gate:
- **5-minute live rollout** (chain several clips or loop) with no drift, no flicker build-up. Measure temporal flicker as error between consecutive output frames after ego-motion warping.
- Quality vs teacher chase-cam renders: LPIPS better than raw splat render; FVD as an optional extra.
- Fits the per-tick budget on the Spark.

### Phase 4b (experiment, parallel): AVM-style 3D-free generator
- Same generator backbone, but conditioned on the raw synchronized surround frames (KV cache context pool) + the virtual camera query, with no splat render.
- Train on teacher chase-cam targets plus real-camera targets (predict a held-out real camera from the others).
- Compare with Phase 4 on the same clips: LPIPS vs teacher, flicker, geometric stability when orbiting the camera, latency. Keep whichever wins, or use the 3D-free model as the fallback when splats fail.

### Phase 5: Demo polish and ports (target: 1 to 2 weeks)
Tasks:
- Ego-car model with cubemap reflections; chevrons, path ribbon, parking pins; smooth camera control.
- Mac runtime port (MLX/Core ML + Metal rasterizer).
- Run on a real Tesla clip (calibrated per 6.5).
- Final side-by-side video: our view vs Tesla's Reality View footage.

Gate:
- Real-time on the Spark, ~10 Hz or better on the Mac, and holds up on a never-seen Tesla clip.

---

## 9. Testing and metrics (always on)

- **Causality test:** full-clip run with the harness in strict mode; zero `FutureFrameAccess`.
- **Latency:** per-stage CUDA-event timings; p50/p95/max per run; dropped ticks count. Saved to `metrics.json` and drawn in the HUD.
- **Reconstruction quality:** PSNR, SSIM, LPIPS on held-out real cameras; reported for whole image and for dynamic-object regions (from 3D box projections).
- **Generator quality:** LPIPS vs teacher chase-cam; temporal flicker metric; optional FVD.
- **Memory:** peak GPU/unified memory; Gaussian count over time.
- **Regression videos:** every phase saves the same clip's demo mp4 so we can compare side by side.

---

## 10. Risks to keep in mind

- The chase cam sees areas no camera saw (car roofs, behind the ego car). Splats leave holes; the generator must fill them plausibly.
- The student can't beat the teacher where the teacher is weak. Mitigate with many clips and real-camera losses.
- Streaming map drift on long drives. Keep a moving window and age out Gaussians.
- Tesla clips lack calibration and poses.
- Spark throughput is unproven for this mix until Phase 1 measures it.

---

## 12. References

**Tesla Reality View**
- Elon Musk on X, 22 Nov 2026: conditional mean-flow model on UVE features, ~1B diffusion model, 8 frames at 36 fps, 18 Hz, half a TRIP accelerator.
- Ashok Elluswamy, Tesla's approach to autonomy / Generative Gaussian Splatting: https://x.com/aelluswamy/status/1981644831790379245
- Electric Vehicles, Musk on Reality View's diffusion model: https://eletric-vehicles.com/tesla/tesla-cars-to-stay-on-ai4-chip-as-ai5-goes-to-optimus-musk-says/
- Gizmodo, "It's like GTA": https://gizmodo.com/its-like-gta-musk-touts-video-game-like-update-to-tesla-fsd-2000843584
- Teslarati, FSD v15 release notes: https://teslarati.com/tesla-full-self-driving-v15-rollout-begins-full-release-notes-improvements
- Commentary threads on X by @tslaming: https://x.com/tslaming/status/2124474912161087636 and https://x.com/tslaming/status/2124301719798731119

**Generative models (generator [E])**
- MeanFlow: https://arxiv.org/abs/2505.13447
- Self Forcing: https://arxiv.org/abs/2506.08009 (project: https://self-forcing.github.io/)
- Causal Forcing: https://arxiv.org/abs/2602.02214
- AVM, Autoregressive View Model (Meta + Oxford): https://arxiv.org/abs/2611.23417 , project https://autoregressive-view-model.github.io/main.html , author thread on X by @jensenzhoujh
- NVIDIA OmniDreams, real-time generative world model for AV simulation: https://arxiv.org/abs/2606.03159
- X-World (XPeng), streaming multi-camera world model: https://arxiv.org/abs/2603.19979
- GAIA-2 (Wayve), multi-view driving world model: https://arxiv.org/abs/2503.20523
- RAYNOVA, multi-view video generation with novel camera configs: https://arxiv.org/abs/2602.20685
- LidarPainter, one-step diffusion repairing sparse renders: https://ojs.aaai.org/index.php/AAAI/article/view/37449/41411

**Feed-forward and streaming 4D Gaussians (predictor [B])**
- STORM (NVIDIA, ICLR 2025): https://arxiv.org/abs/2501.00602
- DrivingScene (online, two consecutive surround frames): https://arxiv.org/abs/2510.24734
- SLARM (streaming, language-aligned): https://arxiv.org/abs/2603.22893
- ReconDrive (VGGT-based 4DGS): https://arxiv.org/abs/2603.07552
- DGGT (pose-free): https://arxiv.org/abs/2512.03004
- DynamicVGGT: https://arxiv.org/abs/2603.08254
- DynStream (online, unposed video): https://arxiv.org/abs/2610.09720
- DrivingRecon (large 4D reconstruction model): https://arxiv.org/abs/2412.09043

**Per-scene teacher [T] and rendering [D]**
- OmniRe (ICLR 2025): https://ziyc.github.io/omnire , paper https://arxiv.org/abs/2408.16760
- gsplat library: https://arxiv.org/abs/2409.06765 (repo: nerfstudio-project/gsplat)
- NVIDIA multi-GPU / city-scale splatting (for scale ideas): https://arxiv.org/abs/2606.11390

**Data**
- Argoverse 2 (av2 API, public S3 bucket `s3://argoverse/datasets/av2/`)
- nuScenes: https://www.nuscenes.org
- Waymo Open Dataset: https://waymo.com/open
- NATIX multi-camera dataset: https://huggingface.co/datasets/natix-network-org/natix-multi-camera-driving-dataset
- Tesla Model 3 rosbags: https://huggingface.co/datasets/tfoldi/tesla3_av_rosbags
- Tesla dashcam file format (owner's manual): https://www.tesla.com/ownersmanual/model3/en_sg/GUID-F311BBCA-2532-4D04-B88C-DBA784ADEE21.html
- Tesla Model 3 Highland photogrammetry + splatting (ISPRS 2026): https://isprs-archives.copernicus.org/articles/XLVIII-2-W12-2026/25/2026/isprs-archives-XLVIII-2-W12-2026-25-2026.pdf

**Hardware**
- 3DGS on DGX Spark (ARM64 pitfalls): https://dev.classmethod.jp/en/articles/dgx-spark-3dgs-digital-twin/

---
