"""YAML config loading.

Configs are plain YAML mapped to nested dicts. Keeping this minimal on purpose:
validation of specific sections happens in the modules that consume them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dict. Raises if the file is missing or not a mapping."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping at top level")
    return data


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """Write a config dict to YAML (used to snapshot resolved configs per run)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
