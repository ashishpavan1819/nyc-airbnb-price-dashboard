"""Model construction, comparison, tuning, and artifact persistence."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    CV_FOLDS,
    FEATURE_NAMES_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    TRAINING_RESULTS_PATH,
)
from src.evaluate import evaluate_model, metrics_to_frame
from src.features import AirbnbFeatureEngineer
from src.preprocess import remove_outliers
from src.utils import ensure_directory, get_logger, validate_required_columns

LOGGER = get_logger(__name__)


def load_training_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the canonical processed dataset for model training."""
    data_path = Path(path) if path is not None else PROCESSED_DATA_PATH
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Processed data not found at {data_path}. Run preprocessing before training."
        )
    dataframe = pd.read_csv(data_path)
    validate_required_columns(dataframe, (TARGET_COLUMN,), context="Training data")
    return dataframe


def split_training_data(
    dataframe: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible holdout split before model fitting."""
    validate_required_columns(dataframe, (TARGET_COLUMN,), context="Training split")
    features = dataframe.drop(columns=TARGET_COLUMN)
    target = dataframe[TARGET_COLUMN]
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )


def select_training_population(
    dataframe: pd.DataFrame,
    *,
    filter_price_outliers: bool = True,
) -> pd.DataFrame:
    """Define the listing population that the price model is designed to serve.

    Marketplace analytics retain every valid listing. Model training defaults to the
    conventional IQR-bounded price range so rare, extreme prices do not dominate a
    squared-error objective. The policy is recorded in training metadata and can be
    disabled explicitly for experiments.
    """
    if not filter_price_outliers:
        return dataframe.copy()
    return remove_outliers(dataframe)


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing that adapts to engineered numeric and categorical columns."""
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(dtype_include="number"),
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(dtype_include=["object", "category"]),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(regressor: Any) -> Pipeline:
    """Create an end-to-end pipeline from raw listing attributes to predictions."""
    return Pipeline(
        steps=[
            ("features", AirbnbFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("model", regressor),
        ]
    )


def build_candidate_models() -> dict[str, Pipeline]:
    """Build comparable baseline pipelines, adding XGBoost when installed."""
    candidates: dict[str, Pipeline] = {
        "linear_regression": build_model_pipeline(LinearRegression()),
        "random_forest": build_model_pipeline(
            RandomForestRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=2,
                max_features=0.75,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        ),
    }

    try:
        from xgboost import XGBRegressor
    except ImportError:
        LOGGER.warning("XGBoost is not installed; skipping the XGBoost candidate.")
    else:
        candidates["xgboost"] = build_model_pipeline(
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=300,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        )
    return candidates


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Fit each candidate model and return fitted pipelines plus holdout metrics."""
    fitted_models: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, float]] = {}

    for name, pipeline in build_candidate_models().items():
        LOGGER.info("Training %s", name)
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        metrics[name] = evaluate_model(pipeline, X_test, y_test)

    comparison = metrics_to_frame(metrics)
    return fitted_models, comparison


def tune_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    model_name: str,
) -> Pipeline:
    """Tune the selected pipeline using cross-validation on training data only."""
    parameter_grids: dict[str, dict[str, list[Any]]] = {
        "random_forest": {
            "model__n_estimators": [200, 350],
            "model__max_depth": [None, 18],
            "model__min_samples_leaf": [1, 2],
        },
        "xgboost": {
            "model__n_estimators": [250, 400],
            "model__max_depth": [5, 7],
            "model__learning_rate": [0.03, 0.05],
        },
    }
    parameter_grid = parameter_grids.get(model_name)
    if parameter_grid is None:
        LOGGER.info("No tuning grid for %s; retaining fitted baseline.", model_name)
        return pipeline

    LOGGER.info("Tuning %s with %s-fold cross-validation", model_name, CV_FOLDS)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=CV_FOLDS,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    LOGGER.info("Best %s parameters: %s", model_name, search.best_params_)
    return search.best_estimator_


def get_model_feature_names(model: Pipeline) -> list[str]:
    """Return fitted one-hot encoded feature names from an end-to-end pipeline."""
    preprocessor = model.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]


def save_training_artifacts(
    model: Pipeline,
    comparison: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Persist a fitted pipeline and small, inspectable training metadata."""
    ensure_directory(MODEL_PATH.parent)
    joblib.dump(model, MODEL_PATH)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    FEATURE_NAMES_PATH.write_text(
        json.dumps(get_model_feature_names(model), indent=2), encoding="utf-8"
    )
    TRAINING_RESULTS_PATH.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    LOGGER.info("Saved model and training artifacts to %s", MODEL_PATH.parent)


def train_and_save(
    data_path: str | Path | None = None,
    *,
    tune_best_model: bool = False,
    filter_price_outliers: bool = True,
) -> dict[str, Any]:
    """Train, optionally tune, and persist the best holdout-performing pipeline."""
    source_data = load_training_data(data_path)
    dataframe = select_training_population(
        source_data, filter_price_outliers=filter_price_outliers
    )
    X_train, X_test, y_train, y_test = split_training_data(dataframe)
    models, comparison = train_models(X_train, y_train, X_test, y_test)

    best_name = str(comparison.iloc[0]["model"])
    best_model = models[best_name]
    best_metrics = evaluate_model(best_model, X_test, y_test)

    if tune_best_model:
        tuned_model = tune_model(
            best_model, X_train, y_train, model_name=best_name
        )
        tuned_metrics = evaluate_model(tuned_model, X_test, y_test)
        tuned_name = f"{best_name}_tuned"
        comparison = pd.concat(
            [comparison, metrics_to_frame({tuned_name: tuned_metrics})],
            ignore_index=True,
        ).sort_values("rmse", ignore_index=True)
        best_name = tuned_name
        best_model = tuned_model
        best_metrics = tuned_metrics

    metadata: dict[str, Any] = {
        "best_model": best_name,
        "metrics": best_metrics,
        "source_rows": int(len(source_data)),
        "modeling_rows": int(len(dataframe)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target": TARGET_COLUMN,
        "trained_at": datetime.now(UTC).isoformat(),
        "tuned": tune_best_model,
        "price_outliers_filtered": filter_price_outliers,
    }
    save_training_artifacts(best_model, comparison, metadata)
    return metadata


def main() -> None:
    """Run training from the command line."""
    parser = argparse.ArgumentParser(description="Train Airbnb price prediction models.")
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--tune", action="store_true", help="Tune the selected model.")
    parser.add_argument(
        "--keep-price-outliers",
        action="store_true",
        help="Train on all valid prices instead of the default IQR-bounded population.",
    )
    arguments = parser.parse_args()
    train_and_save(
        arguments.data_path,
        tune_best_model=arguments.tune,
        filter_price_outliers=not arguments.keep_price_outliers,
    )


if __name__ == "__main__":
    main()
