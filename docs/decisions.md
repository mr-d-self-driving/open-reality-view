# Decisions log

- **2026-11-23: MacBook (M4 Max, MPS) is the dev and runtime target**; the DGX Spark is optional. All GPU code is plain
  PyTorch (MPS/CUDA/CPU). The Gaussian rasterizer is a custom PyTorch splatter (`rv/splat/raster_torch.py`) since gsplat is CUDA-only.
- **2026-11-23: No off-the-shelf monocular depth / YOLO segmentation in the runtime** (author). The runtime is our own live
  reconstruction. Until our online predictor [B] is trained, geometry comes from a clearly labelled stand-in
  (`rv/splat/oracle.py`): LiDAR depth projected per camera + GT boxes for static/dynamic + velocity. Its per-camera depth,
  labels and velocities are the training targets for [B].
- **2026-11-23: AV2 sync limit 55 ms** (cameras fire staggered over a 50 ms cycle).
- **2026-11-23: "moving" = displaced > 1 m from first sighting or > 1 m/s**, sticky. Instantaneous box speed is too noisy
  (parked cars jitter at ~0.3 m/s). Static Gaussians inside moving boxes are carved from the map every update.
- **2026-11-23: single-image depth is not enough for a photos-only map.** Geometry net v1 (frozen DINOv2-S + DPT head):
  AbsRel 0.195, d1 0.70 on held-out logs. v2 (last 4 blocks fine-tuned, RGB guidance branch, sky supervision):
  AbsRel 0.135, d1 0.86. Both fail in the live map: per-frame errors (~2.6 m at 20 m) are not consistent across
  frames, so accumulation smears ("feathers") and consistency fusion rejects buildings. Next: multi-view [B]
  (temporal + cross-camera cost volume, ManyDepth/MVS-style) as the guide specifies.
- **2026-11-23: painter (generator) trained on LiDAR-stand-in renders first**, self-supervised from held-out cameras
  (front/rear corner cams; pairs with < 55% render coverage dropped). Fine-tune on photos-only renders later.
- **2026-11-23: photorealism over speed** (author). Quality mode (`configs/photoreal.yaml`) is causal but not
  real-time on the Mac; fast mode (`configs/live_hd.yaml`) keeps 20 Hz. Real-time quality is a DGX/TensorRT task.
- **2026-11-23: projective texturing + texture memory** instead of per-Gaussian colours: every pixel samples the
  real photos (visibility from the map rendered per camera, conservative at edges, ego masked); past keyframes
  fill surfaces no current camera sees. Real sky dome from the photos.
- **2026-11-23: hybrid depth.** AI depth (DA-V2 Large) fused with LiDAR is sharp but drifts frame to frame where
  LiDAR is absent (streaks). Use LiDAR-derived depth wherever it exists; AI depth only fills the rest.
- **2026-11-23: unseen areas go to the generator, not to stretched splats.** No hole stretching, confidence gate
  (2 confirming updates), vehicle left/right symmetry completion; painter fills the rest.
- **2026-11-23: AVM** (Meta+Oxford, no code released) adopted as the model for the generative part: "reconstruct
  what the context supports, imagine the rest". Our context painter v3 = render + context frames with
  Plücker-ray camera encoding (AVM uses RoPE translation + pixel-aligned rays).
- **2026-11-23: Tesla dataset** (cameras only) is the real target; rig self-calibrated (focus of expansion);
  motion stereo tried and disabled (noisier on short baselines + wet road).
- **2026-11-23: DGX Spark handover.** All Metal kernels have PyTorch fallbacks (parity-tested); repo on GitHub.
- **2026-11-23: pretrained one-step diffusion as a MASKED final pass** (the author's suggestion). SD-Turbo img2img
  applied only to pixels no real camera observed (observed mask from the texture kernel); global use rejected
  (erases signs, hallucinates at strength >= 0.5). Fixed noise per frame for temporal stability.
- **2026-11-23: Tesla's generator recipe** (latent-conditioned diffusion, previous output + noise, one-step
  mean-flow) is implemented as E2 (`rv/generator/meanflow_painter.py`), on top of our render instead of
  replacing it: Tesla's view is not pixel-accurate by design (gibberish signs), ours keeps real pixels.
