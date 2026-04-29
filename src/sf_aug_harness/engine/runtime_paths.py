from __future__ import annotations

import os
from pathlib import Path


def state_dir() -> Path:
    """Return the local runtime state directory for sf-aug-harness."""
    configured = os.environ.get("SFAUG_HARNESS_STATE_DIR")
    return Path(configured).expanduser() if configured else Path(".sf-aug-harness")


def ensure_state_subdir(name: str) -> Path:
    path = state_dir() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def jobs_dir() -> Path:
    return ensure_state_subdir("jobs")


def cache_dir() -> Path:
    return ensure_state_subdir("cache")


def debug_dir() -> Path:
    return ensure_state_subdir("debug")
