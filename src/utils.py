"""Shared validation, logging, and filesystem utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import LOGS_DIR, PROJECT_NAME


def get_logger(name: str) -> logging.Logger:
    """Return a project logger configured once with a concise console handler."""
    logger = logging.getLogger(f"{PROJECT_NAME}.{name}")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def ensure_directory(path: str | Path) -> Path:
    """Create and return *path* when it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_project_directories() -> None:
    """Create runtime directories used for generated project artifacts."""
    for directory in (LOGS_DIR,):
        ensure_directory(directory)


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str],
    *,
    context: str,
) -> None:
    """Raise a clear error when a DataFrame lacks columns required by an operation."""
    missing = sorted(set(required_columns).difference(dataframe.columns))
    if missing:
        missing_display = ", ".join(missing)
        raise ValueError(f"{context} requires missing columns: {missing_display}.")
