"""Matplotlib runtime configuration shared by plotting modules."""

from __future__ import annotations

import os
from pathlib import Path

from src.config import PROJECT_ROOT


def configure_matplotlib() -> Path:
    """Configure a writable project-local Matplotlib cache before pyplot imports."""
    config_directory = PROJECT_ROOT / ".matplotlib"
    cache_directory = PROJECT_ROOT / ".cache"
    config_directory.mkdir(parents=True, exist_ok=True)
    cache_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(config_directory))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_directory))
    return config_directory
