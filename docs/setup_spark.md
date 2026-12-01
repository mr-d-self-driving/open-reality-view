# DGX Spark setup (NVIDIA GB10, ARM64, CUDA, 128 GB unified memory)

Everything runs on CUDA through PyTorch fallbacks of the Mac's Metal kernels (splat rasterizer, multi-camera
depth, projective texturing); parity is tested in `tests/test_backend_parity.py`. Device selection is
automatic (`rv/runtime/device.py`: CUDA > MPS > CPU).

## 1. Environment

```bash
git clone https://github.com/niconielsen32/open-reality-view.git && cd open-reality-view
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv
# PyTorch with CUDA for aarch64 (pick the wheel index matching the Spark's CUDA version)
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
`requirements.lock.txt` is the exact Mac environment (versions to match; torch differs by platform).
Note any ARM64 build issues here as they come up.

Verified on the Spark (23 Nov 2026):
- Use the **cu130** index (`--index-url https://download.pytorch.org/whl/cu130`): torch 2.14.1+cu130 supports the
  GB10 (sm_121) natively. cu128 only runs through PTX fallback.
- Also install `diffusers accelerate` (masked SD-Turbo pass; not in pyproject yet).
- If ROS is sourced, its `PYTHONPATH` breaks pytest (launch_testing plugin): run with `env -u PYTHONPATH`.
- `~/data` must be writable by your user (on this Spark it was root-owned); the configs hard-code `~/data/...`.

## 2. Data

```bash
sudo apt-get install -y ffmpeg   # video encoding
# s5cmd for AV2: https://github.com/peak/s5cmd/releases (linux arm64 binary)
./scripts/download_av2_log.sh d5fa4d54-74ba-369c-a758-636441ad7f07
python -c "from huggingface_hub import snapshot_download as s; s('cfahlgren1/tesla-fsd-drive-5min', repo_type='dataset', local_dir='$HOME/data/tesla_fsd')"
```
Training sets are rebuilt from scratch on the Spark (see `docs/data.md`).

## 2c. GPU video encode

`rv/runtime/video.py` uses `h264_nvenc` when ffmpeg has it (check `ffmpeg -hide_banner -encoders | grep nvenc`);
otherwise libx264 on the CPU.

## 3. Smoke test

```bash
.venv/bin/python -m pytest -q
./scripts/run_demo.sh d5fa4d54-74ba-369c-a758-636441ad7f07      # full-quality tour, about 25 minutes
```
