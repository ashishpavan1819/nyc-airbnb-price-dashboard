"""Deterministic feature engineering shared by training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import FEATURE_SOURCE_COLUMNS, MODEL_EXCLUDED_COLUMNS
from src.utils import validate_required_columns

EARTH_RADIUS_KM = 6_371.0088
MIDTOWN_MANHATTAN = (40.7580, -73.9855)
NYC_CENTER = (40.7128, -74.0060)
BOROUGH_CENTERS = {
    "Bronx": (40.8448, -73.8648),
    "Brooklyn": (40.6782, -73.9442),
    "Manhattan": (40.7831, -73.9712),
    "Queens": (40.7282, -73.7949),
    "Staten Island": (40.5795, -74.1502),
}


def drop_unused_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without identifiers and free-text fields excluded from modeling."""
    return dataframe.drop(columns=list(MODEL_EXCLUDED_COLUMNS), errors="ignore").copy()


def create_review_density(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add reviews per available day, protecting against a zero denominator."""
    validate_required_columns(
        dataframe,
        ("number_of_reviews", "availability_365"),
        context="Review-density feature engineering",
    )
    featured = dataframe.copy()
    denominator = featured["availability_365"].clip(lower=0).add(1)
    featured["review_density"] = featured["number_of_reviews"] / denominator
    return featured


def create_availability_category(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Bucket annual availability into low, medium, and high categories."""
    validate_required_columns(
        dataframe, ("availability_365",), context="Availability feature engineering"
    )
    featured = dataframe.copy()
    featured["availability_category"] = pd.cut(
        featured["availability_365"],
        bins=[-np.inf, 90, 180, np.inf],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    return featured


def create_minimum_nights_category(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Bucket minimum stay requirements into interpretable categories."""
    validate_required_columns(
        dataframe, ("minimum_nights",), context="Minimum-nights feature engineering"
    )
    featured = dataframe.copy()
    featured["minimum_nights_category"] = pd.cut(
        featured["minimum_nights"],
        bins=[-np.inf, 3, 7, 30, np.inf],
        labels=["Short", "Medium", "Long", "Very Long"],
        include_lowest=True,
    )
    return featured


def create_host_size(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Bucket a host's listing count into portfolio-size categories."""
    validate_required_columns(
        dataframe,
        ("calculated_host_listings_count",),
        context="Host-size feature engineering",
    )
    featured = dataframe.copy()
    featured["host_size"] = pd.cut(
        featured["calculated_host_listings_count"],
        bins=[-np.inf, 1, 5, 20, np.inf],
        labels=["Single", "Small", "Medium", "Large"],
        include_lowest=True,
    )
    return featured


def _haversine_distance_km(
    latitude: pd.Series,
    longitude: pd.Series,
    destination_latitude: pd.Series | float,
    destination_longitude: pd.Series | float,
) -> pd.Series:
    """Calculate great-circle distance from row coordinates to a destination."""
    origin_latitude = np.radians(latitude.astype(float))
    origin_longitude = np.radians(longitude.astype(float))
    target_latitude = np.radians(destination_latitude)
    target_longitude = np.radians(destination_longitude)

    latitude_delta = target_latitude - origin_latitude
    longitude_delta = target_longitude - origin_longitude
    central_angle = (
        np.sin(latitude_delta / 2.0) ** 2
        + np.cos(origin_latitude)
        * np.cos(target_latitude)
        * np.sin(longitude_delta / 2.0) ** 2
    )
    return pd.Series(
        2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(central_angle)),
        index=latitude.index,
    )


def create_geo_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add distance-based location features from listing coordinates."""
    validate_required_columns(
        dataframe,
        ("latitude", "longitude", "neighbourhood_group"),
        context="Geo feature engineering",
    )
    featured = dataframe.copy()
    latitude = featured["latitude"].astype(float)
    longitude = featured["longitude"].astype(float)
    borough_centers = featured["neighbourhood_group"].map(
        lambda borough: BOROUGH_CENTERS.get(str(borough), NYC_CENTER)
    )
    borough_latitude = borough_centers.map(lambda center: center[0]).astype(float)
    borough_longitude = borough_centers.map(lambda center: center[1]).astype(float)

    featured["distance_to_midtown_km"] = _haversine_distance_km(
        latitude, longitude, MIDTOWN_MANHATTAN[0], MIDTOWN_MANHATTAN[1]
    )
    featured["distance_to_borough_center_km"] = _haversine_distance_km(
        latitude, longitude, borough_latitude, borough_longitude
    )
    featured["north_south_km_from_nyc_center"] = (
        latitude - NYC_CENTER[0]
    ) * 111.32
    featured["east_west_km_from_nyc_center"] = (
        longitude - NYC_CENTER[1]
    ) * 111.32 * np.cos(np.radians(NYC_CENTER[0]))
    return featured


def create_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create the complete model feature set from raw listing attributes.

    Input rows are never mutated. Identifier and free-text fields are dropped only after
    the deterministic engineered features have been created.
    """
    validate_required_columns(
        dataframe, FEATURE_SOURCE_COLUMNS, context="Feature engineering"
    )
    featured = dataframe.copy()
    for transform in (
        create_review_density,
        create_availability_category,
        create_minimum_nights_category,
        create_host_size,
        create_geo_features,
    ):
        featured = transform(featured)
    return drop_unused_columns(featured)


class AirbnbFeatureEngineer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible wrapper around :func:`create_features`.

    Keeping this transformer inside the model pipeline ensures that inference applies
    precisely the same feature transformations used during training.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "AirbnbFeatureEngineer":
        """Validate the source schema and remember generated feature names."""
        transformed = create_features(X)
        self.feature_names_out_ = np.asarray(transformed.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate model-ready feature columns from raw listing fields."""
        return create_features(X)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return generated feature names after the transformer has been fitted."""
        if not hasattr(self, "feature_names_out_"):
            raise AttributeError("Fit AirbnbFeatureEngineer before requesting feature names.")
        return self.feature_names_out_
