"""SHAP explainability utilities for fitted price-prediction pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.plotting import configure_matplotlib

configure_matplotlib()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import RANDOM_STATE, SHAP_FEATURE_IMPORTANCE_PATH
from src.features import create_features
from src.predict import load_model
from src.utils import ensure_directory


def transform_for_explanation(model: Any, dataframe: pd.DataFrame) -> pd.DataFrame:
    """Transform raw listing rows into named features consumed by the final estimator."""
    named_steps = getattr(model, "named_steps", {})
    if "preprocessor" not in named_steps or "model" not in named_steps:
        raise ValueError("Explainability requires a fitted sklearn pipeline with model steps.")

    if "features" in named_steps:
        engineered = named_steps["features"].transform(dataframe)
    else:
        engineered = create_features(dataframe)

    preprocessor = named_steps["preprocessor"]
    transformed = preprocessor.transform(engineered)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return pd.DataFrame(
        np.asarray(transformed, dtype=np.float64),
        columns=preprocessor.get_feature_names_out(),
        index=dataframe.index,
    )


def compute_shap_values(
    dataframe: pd.DataFrame,
    *,
    model: Any | None = None,
    max_samples: int = 100,
    background_samples: int = 25,
) -> Any:
    """Compute SHAP values on a deterministic, bounded sample of raw listing rows."""
    if max_samples < 1 or background_samples < 1:
        raise ValueError("Sample sizes for SHAP explanations must be at least one.")
    fitted_model = model if model is not None else load_model()
    if dataframe.empty:
        raise ValueError("At least one listing is required for SHAP explanations.")

    sample = dataframe.sample(
        n=min(max_samples, len(dataframe)), random_state=RANDOM_STATE
    ).copy()
    transformed = transform_for_explanation(fitted_model, sample)
    estimator = fitted_model.named_steps["model"]

    try:
        import shap
    except ImportError as error:
        raise ImportError("Install the 'shap' package to generate explanations.") from error

    # The permutation explainer is model-agnostic and avoids platform-specific native
    # TreeExplainer failures seen with some XGBoost and Python binary combinations.
    background_data = transformed.sample(
        n=min(background_samples, len(transformed)), random_state=RANDOM_STATE
    )
    background = shap.maskers.Independent(background_data)
    explainer = shap.Explainer(estimator.predict, background, algorithm="permutation")
    minimum_evaluations = 2 * transformed.shape[1] + 1
    return explainer(transformed, max_evals=minimum_evaluations)


def plot_global_feature_importance(shap_values: Any, *, max_display: int = 20) -> Figure:
    """Return a stable Matplotlib view of mean absolute SHAP importance."""
    importance = pd.Series(
        np.abs(np.asarray(shap_values.values)).mean(axis=0),
        index=[str(feature) for feature in shap_values.feature_names],
    ).nlargest(max_display).sort_values()
    figure, axis = plt.subplots(figsize=(11, 8))
    axis.barh(importance.index, importance.values, color="#147d92")
    axis.set(
        title="Global Feature Importance",
        xlabel="Mean absolute SHAP value",
        ylabel="Feature",
    )
    figure.tight_layout()
    return figure


def plot_local_explanation(shap_values: Any, *, row_index: int = 0) -> Figure:
    """Return a stable signed-SHAP chart explaining one sampled prediction."""
    if not 0 <= row_index < len(shap_values):
        raise IndexError("row_index is outside the available SHAP sample.")
    row_values = np.asarray(shap_values.values[row_index])
    feature_names = np.asarray([str(feature) for feature in shap_values.feature_names])
    selected_indices = np.argsort(np.abs(row_values))[-15:]
    selected_indices = selected_indices[np.argsort(row_values[selected_indices])]

    figure, axis = plt.subplots(figsize=(10, 7))
    colors = np.where(row_values[selected_indices] >= 0, "#d1495b", "#147d92")
    axis.barh(
        feature_names[selected_indices], row_values[selected_indices], color=colors
    )
    axis.axvline(0, color="#1d2a30", linewidth=1)
    axis.set(
        title=f"Local Explanation for Sample {row_index}",
        xlabel="SHAP value contribution",
        ylabel="Feature",
    )
    figure.tight_layout()
    return figure


def save_global_feature_importance(
    shap_values: Any,
    path: str | Path | None = None,
) -> Path:
    """Save a global SHAP importance figure and return its output path."""
    output_path = Path(path) if path is not None else SHAP_FEATURE_IMPORTANCE_PATH
    ensure_directory(output_path.parent)
    figure = plot_global_feature_importance(shap_values)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
