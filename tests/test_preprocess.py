"""Tests for loading-independent preprocessing behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_COLUMNS
from src.preprocess import clean_data, remove_outliers, save_processed_data


def make_raw_data() -> pd.DataFrame:
    """Build a small raw-data fixture matching the project source schema."""
    rows = [
        [
            1,
            None,
            10,
            None,
            "Brooklyn",
            "Kensington",
            40.65,
            -73.97,
            "Private room",
            120,
            2,
            8,
            "2019-01-01",
            None,
            1,
            150,
        ],
        [
            1,
            None,
            10,
            None,
            "Brooklyn",
            "Kensington",
            40.65,
            -73.97,
            "Private room",
            120,
            2,
            8,
            "2019-01-01",
            None,
            1,
            150,
        ],
        [
            2,
            "Zero price",
            11,
            "Taylor",
            "Queens",
            "Astoria",
            40.76,
            -73.92,
            "Entire home/apt",
            0,
            3,
            4,
            "2019-02-01",
            0.2,
            2,
            200,
        ],
    ]
    return pd.DataFrame(rows, columns=RAW_DATA_COLUMNS)


class PreprocessTests(unittest.TestCase):
    """Verify stable cleaning and persistence behavior."""

    def test_clean_data_removes_duplicates_and_invalid_prices(self) -> None:
        cleaned = clean_data(make_raw_data())

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "name"], "Unknown")
        self.assertEqual(cleaned.loc[0, "host_name"], "Unknown")
        self.assertEqual(cleaned.loc[0, "reviews_per_month"], 0.0)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cleaned["last_review"]))

    def test_remove_outliers_uses_iqr_bounds(self) -> None:
        prices = pd.DataFrame({"price": [90, 100, 105, 110, 1_000]})
        filtered = remove_outliers(prices)

        self.assertEqual(filtered["price"].tolist(), [90, 100, 105, 110])

    def test_save_processed_data_writes_csv(self) -> None:
        cleaned = clean_data(make_raw_data())
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "processed.csv"
            saved_path = save_processed_data(cleaned, output_path)

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.is_file())


if __name__ == "__main__":
    unittest.main()
