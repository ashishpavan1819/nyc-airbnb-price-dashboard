"""Data loading helpers for the Streamlit web app."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH


def load_listings(path: str | Path | None = None) -> pd.DataFrame:
    """Load the processed listings dataset used by the dashboard."""
    data_path = Path(path) if path is not None else PROCESSED_DATA_PATH
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Processed listings not found at {data_path}. Add clean_airbnb.csv there."
        )
    return pd.read_csv(data_path)
