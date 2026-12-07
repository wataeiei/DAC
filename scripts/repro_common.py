#!/usr/bin/env python3
"""Shared helpers for the public reproduction entry points."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def load_config(path: str | Path) -> tuple[Path, dict[str, Any]]:
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    if not config_path.is_file():
        raise SystemExit(
            f"Configuration not found: {config_path}\n"
            "Copy configs/paths.example.yaml to configs/paths.yaml and edit the paths."
        )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"Configuration must contain a YAML mapping: {config_path}")
    return config_path, data


def expand(value: str | Path, *, root: Path = ROOT) -> Path:
    value = os.path.expandvars(str(value))
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def image_count(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)


def dataset_config(config: dict[str, Any], name: str) -> dict[str, Any]:
    datasets = config.get("datasets", {})
    key = name.lower()
    if key not in datasets:
        raise SystemExit(f"Dataset {name!r} is absent from the configuration.")
    entry = datasets[key]
    if not isinstance(entry, dict):
        raise SystemExit(f"datasets.{key} must be a mapping.")
    return entry


def path_value(mapping: dict[str, Any], key: str, *, required: bool = True) -> Path | None:
    value = mapping.get(key)
    if value in (None, ""):
        if required:
            raise SystemExit(f"Missing configuration field: {key}")
        return None
    return expand(value)
