"""Config loading and run directories: runs/<date>_<name>/ with config, log, metrics.json, demo.mp4."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def make_run_dir(name: str, cfg: dict) -> Path:
    run = REPO / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(run / "log.txt"), logging.StreamHandler()],
        force=True,
    )
    return run


def write_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
