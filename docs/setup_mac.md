# Mac setup
```bash
brew install s5cmd ffmpeg
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]" torch torchvision transformers ultralytics
./scripts/download_av2_log.sh d5fa4d54-74ba-369c-a758-636441ad7f07     # ~0.86 GB into ~/data/av2
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_viewer.py --config configs/phase0.yaml     # q to quit
```
