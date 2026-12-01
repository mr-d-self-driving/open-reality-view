#!/usr/bin/env bash
# Download one Argoverse 2 Sensor log from the public S3 bucket (no login needed).
# Usage: scripts/download_av2_log.sh <LOG_ID> [split=val] [dest=~/data/av2]
# Skips the two stereo cameras by default (not used by the runtime); set WITH_STEREO=1 to include them.
set -euo pipefail
LOG_ID=${1:?usage: $0 <LOG_ID> [split] [dest]}
SPLIT=${2:-val}
DEST=${3:-$HOME/data/av2}
command -v s5cmd >/dev/null || { echo "install s5cmd: brew install s5cmd | pip install s5cmd"; exit 1; }
SRC="s3://argoverse/datasets/av2/sensor/${SPLIT}/${LOG_ID}"
mkdir -p "$DEST/$LOG_ID"
EXCLUDE=()
[[ "${WITH_STEREO:-0}" == "1" ]] || EXCLUDE=(--exclude "*stereo_front_*")
s5cmd --no-sign-request cp "${EXCLUDE[@]}" "$SRC/*" "$DEST/$LOG_ID/"
echo "done: $DEST/$LOG_ID ($(du -sh "$DEST/$LOG_ID" | cut -f1))"
