#!/usr/bin/env bash
# One command from nothing to a video: download one Argoverse 2 log (if missing) and render the camera tour.
#   scripts/run_demo.sh [LOG_ID] [extra run_live.py flags]
#   scripts/run_demo.sh d5fa4d54-74ba-369c-a758-636441ad7f07 --save_world ~/data/worlds/wynwood   # also save for the viewer
# Environment: DATA=~/data/av2 (where logs live), PY=.venv/bin/python
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_ID=${1:-d5fa4d54-74ba-369c-a758-636441ad7f07}
shift || true
DATA=${DATA:-$HOME/data/av2}
PY=${PY:-.venv/bin/python}
[ -d "$DATA/$LOG_ID/sensors" ] || PATH="$(dirname "$PY"):$PATH" ./scripts/download_av2_log.sh "$LOG_ID" val "$DATA"
exec env -u PYTHONPATH "$PY" scripts/run_live.py --config configs/reality_view_av2.yaml --log_path "$DATA/$LOG_ID" \
  --headless --tour --name "demo_${LOG_ID:0:8}" "$@"
