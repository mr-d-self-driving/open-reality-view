#!/usr/bin/env python
"""Stream AV2 train logs one at a time: download (every Nth camera frame + LiDAR + metadata), convert to
compact depth-net samples, delete the raw log. Peak disk ~1 GB.

  python scripts/prep_depth_dataset.py --n_logs 30 --out ~/data/rv_depth
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.data.av2_log import RING_CAMERAS  # noqa: E402
from rv.data.depth_dataset import prep_log  # noqa: E402

BUCKET = "s3://argoverse/datasets/av2/sensor"


def s5(*args: str) -> str:
    return subprocess.run(["s5cmd", "--no-sign-request", *args], check=True, capture_output=True, text=True).stdout


def fetch(split: str, log_id: str, dest: Path, every: int) -> None:
    files = [line.split()[-1] for line in s5("ls", f"{BUCKET}/{split}/{log_id}/*").splitlines() if line.strip()]
    keep = []
    cams: dict[str, list[str]] = {c: [] for c in RING_CAMERAS}
    for f in files:
        parts = f.split("/")
        if parts[0] == "sensors" and parts[1] == "cameras":
            if parts[2] in cams:
                cams[parts[2]].append(f)
        elif not f.startswith("map/"):
            keep.append(f)
    for c, lst in cams.items():
        keep += sorted(lst)[::every]
    cmds = dest / "cmds.txt"
    cmds.write_text("".join(f"cp {BUCKET}/{split}/{log_id}/{f} {dest / log_id / f}\n" for f in keep))
    s5("run", str(cmds))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_logs", type=int, default=30)
    ap.add_argument("--split", default="train")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", default="~/data/rv_depth")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logs = sorted(line.split()[-1].rstrip("/") for line in s5("ls", f"{BUCKET}/{args.split}/").splitlines() if "DIR" in line)
    random.Random(args.seed).shuffle(logs)
    done = {p.name for p in out.iterdir() if (p / "index.jsonl").exists()}
    todo = [l for l in logs if l not in done][: max(0, args.n_logs - len(done))]
    for i, log_id in enumerate(todo):
        t0 = time.time()
        tmp = Path(tempfile.mkdtemp(prefix="av2_", dir=out.parent))
        try:
            fetch(args.split, log_id, tmp, args.every)
            n = prep_log(tmp / log_id, out, every=1)  # frames were already subsampled at download
            print(f"[{i + 1}/{len(todo)}] {log_id}: {n} samples in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # skip broken logs, keep going
            print(f"[{i + 1}/{len(todo)}] {log_id}: FAILED {e!r}", flush=True)
            shutil.rmtree(out / log_id, ignore_errors=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
