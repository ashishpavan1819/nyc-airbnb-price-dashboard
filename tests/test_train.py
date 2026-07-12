"""Tests for training-population policy."""

from __future__ import annotations

import unittest

import pandas as pd

from src.train import select_training_population


class TrainingPopulationTests(unittest.TestCase):
    """Verify the explicit default treatment of extreme target values."""

    def test_default_population_excludes_price_outliers(self) -> None:
        listings = pd.DataFrame({"price": [90, 100, 105, 110, 1_000]})

        selected = select_training_population(listings)

        self.assertEqual(selected["price"].tolist(), [90, 100, 105, 110])

    def test_population_can_retain_outliers_for_experiments(self) -> None:
        listings = pd.DataFrame({"price": [90, 100, 105, 110, 1_000]})

        selected = select_training_population(listings, filter_price_outliers=False)

        pd.testing.assert_frame_equal(selected, listings)


if __name__ == "__main__":
    unittest.main()
