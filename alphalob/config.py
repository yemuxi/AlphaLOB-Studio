"""Configuration loader and deterministic config_hash utility."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(name: str) -> dict[str, Any]:
    """Load a YAML config file from `configs/` by filename (with or without .yaml)."""
    fname = name if name.endswith(".yaml") else f"{name}.yaml"
    path = CONFIG_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load all YAML files in `configs/` keyed by stem name."""
    result: dict[str, dict[str, Any]] = {}
    if not CONFIG_DIR.exists():
        return result
    for p in sorted(CONFIG_DIR.glob("*.yaml")):
        with p.open("r", encoding="utf-8") as f:
            result[p.stem] = yaml.safe_load(f) or {}
    return result


def compute_config_hash(configs: dict[str, Any] | None = None) -> str:
    """Compute a deterministic SHA-256 short hash over all configs."""
    cfg = configs if configs is not None else load_all_configs()
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def get_git_commit() -> str:
    """Return short HEAD commit hash, or 'uncommitted' if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"
