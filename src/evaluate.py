"""Regression evaluation helpers and diagnostic visualizations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.plotting import configure_matplotlib

configure_matplotlib()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Calculate standard regression metrics in the original price units."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "r2": float(r2_score(actual_values, predicted_values)),
    }


def evaluate_model(
    model: Any,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, float]:
    """Predict with a fitted model and return its regression metrics."""
    return evaluate_predictions(target, model.predict(features))


def metrics_to_frame(results: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Convert named model metrics into a comparison table sorted by RMSE."""
    comparison = pd.DataFrame.from_dict(results, orient="index")
    comparison.index.name = "model"
    return comparison.reset_index().sort_values("rmse").reset_index(drop=True)


def plot_actual_vs_predicted(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> plt.Figure:
    """Return a diagnostic scatter plot comparing actual and predicted prices."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    lower_limit = min(actual_values.min(), predicted_values.min())
    upper_limit = max(actual_values.max(), predicted_values.max())

    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual_values, predicted_values, alpha=0.28, edgecolor="none")
    axis.plot([lower_limit, upper_limit], [lower_limit, upper_limit], color="#d1495b")
    axis.set(
        title="Actual vs Predicted Price",
        xlabel="Actual price ($)",
        ylabel="Predicted price ($)",
    )
    figure.tight_layout()
    return figure


def plot_residuals(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> plt.Figure:
    """Return a residual diagnostic plot for a model's predictions."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    residuals = actual_values - predicted_values

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(predicted_values, residuals, alpha=0.28, edgecolor="none")
    axis.axhline(0, color="#d1495b", linewidth=1.5)
    axis.set(
        title="Prediction Residuals",
        xlabel="Predicted price ($)",
        ylabel="Actual minus predicted ($)",
    )
    figure.tight_layout()
    return figure
