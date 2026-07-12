"""Validated prediction helpers for trained Airbnb price models."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, PREDICTION_INPUT_COLUMNS
from src.features import create_features
from src.utils import validate_required_columns


@lru_cache(maxsize=4)
def _load_model_cached(model_path: str) -> Any:
    """Load one model artifact per resolved path for repeated dashboard use."""
    return joblib.load(model_path)


def load_model(path: str | Path | None = None) -> Any:
    """Load a persisted model pipeline from disk."""
    model_path = Path(path) if path is not None else MODEL_PATH
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train a model before requesting predictions."
        )
    return _load_model_cached(str(model_path.resolve()))


def build_listing_frame(listing: Mapping[str, Any]) -> pd.DataFrame:
    """Convert a listing mapping into a validated single-row prediction DataFrame."""
    missing = sorted(set(PREDICTION_INPUT_COLUMNS).difference(listing))
    if missing:
        missing_display = ", ".join(missing)
        raise ValueError(f"Prediction input is missing required fields: {missing_display}.")
    return pd.DataFrame([{column: listing[column] for column in PREDICTION_INPUT_COLUMNS}])


def _prepare_model_input(model: Any, dataframe: pd.DataFrame) -> pd.DataFrame:
    """Prepare features for new pipelines and the legacy pre-feature-engineering model."""
    named_steps = getattr(model, "named_steps", {})
    if "features" in named_steps:
        return dataframe
    return create_features(dataframe)


def predict_dataframe(dataframe: pd.DataFrame, *, model: Any | None = None) -> np.ndarray:
    """Return price predictions for raw listing records.

    A model can be injected for testing or advanced use. When omitted, the configured
    persisted model is loaded automatically.
    """
    validate_required_columns(
        dataframe, PREDICTION_INPUT_COLUMNS, context="Prediction input"
    )
    fitted_model = model if model is not None else load_model()
    model_input = _prepare_model_input(fitted_model, dataframe.copy())
    predictions = np.asarray(fitted_model.predict(model_input), dtype=float)
    return np.clip(predictions, a_min=0, a_max=None)


def predict_listing(listing: Mapping[str, Any], *, model: Any | None = None) -> float:
    """Return a single predicted nightly price for a validated listing mapping."""
    prediction = predict_dataframe(build_listing_frame(listing), model=model)
    return float(prediction[0])
