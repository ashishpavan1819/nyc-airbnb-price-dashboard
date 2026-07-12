"""Central project configuration and filesystem locations."""

from __future__ import annotations

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
VISUALS_DIR: Final[Path] = PROJECT_ROOT / "visuals"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"

RAW_DATA_PATH: Final[Path] = RAW_DATA_DIR / "AB_NYC_2019.csv"
PROCESSED_DATA_PATH: Final[Path] = PROCESSED_DATA_DIR / "clean_airbnb.csv"
MODEL_PATH: Final[Path] = MODELS_DIR / "airbnb_price_model.pkl"
MODEL_COMPARISON_PATH: Final[Path] = MODELS_DIR / "model_comparison.csv"
TRAINING_RESULTS_PATH: Final[Path] = MODELS_DIR / "training_results.json"
FEATURE_NAMES_PATH: Final[Path] = MODELS_DIR / "feature_names.json"
SHAP_FEATURE_IMPORTANCE_PATH: Final[Path] = VISUALS_DIR / "shap_feature_importance.png"

PROJECT_NAME: Final[str] = "airbnb_price_prediction"
TARGET_COLUMN: Final[str] = "price"
RANDOM_STATE: Final[int] = 42
TEST_SIZE: Final[float] = 0.20
CV_FOLDS: Final[int] = 5

RAW_DATA_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "name",
    "host_id",
    "host_name",
    "neighbourhood_group",
    "neighbourhood",
    "latitude",
    "longitude",
    "room_type",
    "price",
    "minimum_nights",
    "number_of_reviews",
    "last_review",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
)

FEATURE_SOURCE_COLUMNS: Final[tuple[str, ...]] = (
    "number_of_reviews",
    "availability_365",
    "minimum_nights",
    "calculated_host_listings_count",
)

MODEL_EXCLUDED_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "name",
    "host_id",
    "host_name",
    "last_review",
)

PREDICTION_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "neighbourhood_group",
    "neighbourhood",
    "latitude",
    "longitude",
    "room_type",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
)
