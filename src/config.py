"""Central project configuration and filesystem locations."""

from __future__ import annotations

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
VISUALS_DIR: Final[Path] = PROJECT_ROOT / "visuals"

PROCESSED_DATA_PATH: Final[Path] = PROCESSED_DATA_DIR / "clean_airbnb.csv"
MODEL_PATH: Final[Path] = MODELS_DIR / "airbnb_price_model.pkl"
SHAP_FEATURE_IMPORTANCE_PATH: Final[Path] = VISUALS_DIR / "shap_feature_importance.png"

TARGET_COLUMN: Final[str] = "price"
RANDOM_STATE: Final[int] = 42

FEATURE_SOURCE_COLUMNS: Final[tuple[str, ...]] = (
    "neighbourhood_group",
    "latitude",
    "longitude",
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
