"""Shared validation and filesystem utilities for the web app."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def ensure_directory(path: str | Path) -> Path:
    """Create and return *path* when it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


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
