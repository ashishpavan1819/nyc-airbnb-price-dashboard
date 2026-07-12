"""Dataset loading, cleaning, optional price filtering, and persistence."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_COLUMNS, RAW_DATA_PATH, TARGET_COLUMN
from src.utils import ensure_directory, get_logger, validate_required_columns

LOGGER = get_logger(__name__)


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw Airbnb listings CSV and validate its expected schema.

    Args:
        path: Optional data path. Defaults to the configured raw dataset.

    Returns:
        The unmodified raw listings DataFrame.
    """
    data_path = Path(path) if path is not None else RAW_DATA_PATH
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Add the Airbnb CSV or pass an explicit path."
        )

    dataframe = pd.read_csv(data_path)
    validate_required_columns(dataframe, RAW_DATA_COLUMNS, context="Raw Airbnb data")
    LOGGER.info("Loaded %s rows from %s", len(dataframe), data_path)
    return dataframe


def clean_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of Airbnb listings without altering price distribution.

    The function removes exact duplicates, fills presentation fields with ``"Unknown"``,
    fills absent monthly review rates with zero, and excludes non-positive target values.
    Price outlier filtering is deliberately separate in :func:`remove_outliers`.
    """
    validate_required_columns(dataframe, RAW_DATA_COLUMNS, context="Data cleaning")
    cleaned = dataframe.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates().copy()
    cleaned["name"] = cleaned["name"].fillna("Unknown")
    cleaned["host_name"] = cleaned["host_name"].fillna("Unknown")
    cleaned["reviews_per_month"] = cleaned["reviews_per_month"].fillna(0.0)
    cleaned = cleaned.loc[cleaned[TARGET_COLUMN].gt(0)].copy()
    cleaned["last_review"] = pd.to_datetime(cleaned["last_review"], errors="coerce")

    LOGGER.info("Cleaned listings from %s to %s rows", initial_rows, len(cleaned))
    return cleaned.reset_index(drop=True)


def calculate_iqr_bounds(
    dataframe: pd.DataFrame,
    *,
    column: str = TARGET_COLUMN,
    multiplier: float = 1.5,
) -> tuple[float, float]:
    """Calculate Tukey IQR bounds for a numeric column."""
    validate_required_columns(dataframe, (column,), context="Outlier calculation")
    if multiplier < 0:
        raise ValueError("The IQR multiplier must be non-negative.")

    first_quartile = float(dataframe[column].quantile(0.25))
    third_quartile = float(dataframe[column].quantile(0.75))
    interquartile_range = third_quartile - first_quartile
    return (
        first_quartile - multiplier * interquartile_range,
        third_quartile + multiplier * interquartile_range,
    )


def remove_outliers(
    dataframe: pd.DataFrame,
    *,
    column: str = TARGET_COLUMN,
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """Return rows within IQR bounds for an explicitly selected column.

    This is intended for a documented analysis or a training-only decision, not as an
    implicit part of general data cleaning.
    """
    lower_bound, upper_bound = calculate_iqr_bounds(
        dataframe, column=column, multiplier=multiplier
    )
    filtered = dataframe.loc[dataframe[column].between(lower_bound, upper_bound)].copy()
    LOGGER.info(
        "Filtered %s outliers from %s using %s bounds [%.2f, %.2f]",
        len(dataframe) - len(filtered),
        column,
        column,
        lower_bound,
        upper_bound,
    )
    return filtered.reset_index(drop=True)


def save_processed_data(
    dataframe: pd.DataFrame,
    path: str | Path | None = None,
) -> Path:
    """Persist processed listings to the canonical processed-data location."""
    validate_required_columns(dataframe, RAW_DATA_COLUMNS, context="Processed data")
    output_path = Path(path) if path is not None else PROCESSED_DATA_PATH
    ensure_directory(output_path.parent)
    dataframe.to_csv(output_path, index=False)
    LOGGER.info("Saved %s processed rows to %s", len(dataframe), output_path)
    return output_path


def main() -> None:
    """Run the canonical preprocessing workflow from the command line."""
    parser = argparse.ArgumentParser(description="Clean the Airbnb listings dataset.")
    parser.add_argument("--input-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument(
        "--remove-price-outliers",
        action="store_true",
        help="Apply explicit IQR price filtering before saving output.",
    )
    arguments = parser.parse_args()

    cleaned = clean_data(load_data(arguments.input_path))
    if arguments.remove_price_outliers:
        cleaned = remove_outliers(cleaned)
    save_processed_data(cleaned, arguments.output_path)


if __name__ == "__main__":
    main()
