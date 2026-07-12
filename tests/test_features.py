"""Tests for deterministic Airbnb feature engineering."""

from __future__ import annotations

import unittest

import pandas as pd

from src.features import AirbnbFeatureEngineer, create_features


def make_listing_frame() -> pd.DataFrame:
    """Build raw records with all fields needed by feature engineering."""
    return pd.DataFrame(
        {
            "id": [1, 2],
            "name": ["A", "B"],
            "host_id": [10, 20],
            "host_name": ["Alex", "Blair"],
            "last_review": ["2019-01-01", "2019-02-01"],
            "neighbourhood_group": ["Brooklyn", "Manhattan"],
            "neighbourhood": ["Kensington", "Chelsea"],
            "latitude": [40.65, 40.74],
            "longitude": [-73.97, -74.00],
            "room_type": ["Private room", "Entire home/apt"],
            "minimum_nights": [2, 12],
            "number_of_reviews": [20, 10],
            "reviews_per_month": [1.0, 0.5],
            "calculated_host_listings_count": [1, 7],
            "availability_365": [0, 200],
        }
    )


class FeatureEngineeringTests(unittest.TestCase):
    """Verify generated values, categories, and model exclusions."""

    def test_create_features_adds_expected_columns(self) -> None:
        featured = create_features(make_listing_frame())

        self.assertIn("review_density", featured.columns)
        self.assertIn("availability_category", featured.columns)
        self.assertIn("minimum_nights_category", featured.columns)
        self.assertIn("host_size", featured.columns)
        self.assertNotIn("name", featured.columns)
        self.assertAlmostEqual(featured.loc[0, "review_density"], 20.0)
        self.assertEqual(str(featured.loc[1, "availability_category"]), "High")
        self.assertEqual(str(featured.loc[1, "host_size"]), "Medium")

    def test_sklearn_transformer_matches_function_output(self) -> None:
        raw = make_listing_frame()
        transformed = AirbnbFeatureEngineer().fit_transform(raw)

        pd.testing.assert_frame_equal(transformed, create_features(raw))


if __name__ == "__main__":
    unittest.main()
