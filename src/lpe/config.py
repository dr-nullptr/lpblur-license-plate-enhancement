"""Configuration loading and project paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config and resolve all ``paths`` entries to absolute paths."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["paths"] = {k: (PROJECT_ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create output directories if they do not exist."""
    p = cfg["paths"]
    for key in ("subset_dir", "results_dir", "figures_dir", "tables_dir", "docs_dir"):
        Path(p[key]).mkdir(parents=True, exist_ok=True)
    Path(p["params_file"]).parent.mkdir(parents=True, exist_ok=True)
