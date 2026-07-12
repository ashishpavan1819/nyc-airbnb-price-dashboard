"""Tests for validated prediction input and compatibility helpers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.predict import build_listing_frame, predict_dataframe, predict_listing


def listing() -> dict[str, object]:
    """Return a complete raw prediction payload."""
    return {
        "neighbourhood_group": "Brooklyn",
        "neighbourhood": "Kensington",
        "latitude": 40.65,
        "longitude": -73.97,
        "room_type": "Private room",
        "minimum_nights": 2,
        "number_of_reviews": 20,
        "reviews_per_month": 1.2,
        "calculated_host_listings_count": 1,
        "availability_365": 140,
    }


class LegacyModelStub:
    """Minimal model stub that requires legacy engineered feature input."""

    named_steps: dict[str, object] = {}

    def predict(self, dataframe: pd.DataFrame) -> np.ndarray:
        if "review_density" not in dataframe.columns:
            raise AssertionError("Expected engineered legacy input.")
        return np.full(len(dataframe), 125.0)


class PipelineModelStub:
    """Minimal new-pipeline stub that requires unmodified raw input."""

    named_steps: dict[str, object] = {"features": object()}

    def predict(self, dataframe: pd.DataFrame) -> np.ndarray:
        if "review_density" in dataframe.columns:
            raise AssertionError("New pipelines should receive raw input.")
        return np.full(len(dataframe), 225.0)


class PredictionTests(unittest.TestCase):
    """Verify boundary validation and model compatibility behavior."""

    def test_build_listing_frame_rejects_missing_fields(self) -> None:
        incomplete = listing()
        incomplete.pop("latitude")

        with self.assertRaisesRegex(ValueError, "latitude"):
            build_listing_frame(incomplete)

    def test_legacy_model_receives_engineered_features(self) -> None:
        prediction = predict_listing(listing(), model=LegacyModelStub())

        self.assertEqual(prediction, 125.0)

    def test_new_pipeline_receives_raw_features(self) -> None:
        dataframe = build_listing_frame(listing())
        prediction = predict_dataframe(dataframe, model=PipelineModelStub())

        np.testing.assert_array_equal(prediction, np.asarray([225.0]))


if __name__ == "__main__":
    unittest.main()
