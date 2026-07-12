"""Reusable EDA charts for notebooks, reports, and Streamlit pages."""

from __future__ import annotations

from src.plotting import configure_matplotlib

configure_matplotlib()

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from matplotlib.figure import Figure

from src.config import TARGET_COLUMN
from src.utils import validate_required_columns


def plot_price_distribution(dataframe: pd.DataFrame, *, bins: int = 50) -> Figure:
    """Return a histogram of nightly listing prices."""
    validate_required_columns(dataframe, (TARGET_COLUMN,), context="Price distribution")
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(dataframe[TARGET_COLUMN], bins=bins, color="#147d92", edgecolor="white")
    axis.set(
        title="Distribution of Airbnb Prices",
        xlabel="Nightly price ($)",
        ylabel="Number of listings",
    )
    figure.tight_layout()
    return figure


def plot_average_price_by_category(
    dataframe: pd.DataFrame,
    category: str,
    *,
    title: str | None = None,
) -> Figure:
    """Return a bar chart of average listing price for a categorical column."""
    validate_required_columns(
        dataframe, (category, TARGET_COLUMN), context="Average-price chart"
    )
    averages = dataframe.groupby(category, observed=True)[TARGET_COLUMN].mean().sort_values(
        ascending=False
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    averages.plot(kind="bar", ax=axis, color="#d1495b")
    axis.set(
        title=title or f"Average Price by {category.replace('_', ' ').title()}",
        xlabel=category.replace("_", " ").title(),
        ylabel="Average price ($)",
    )
    axis.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    return figure


def plot_listing_count_by_borough(dataframe: pd.DataFrame) -> Figure:
    """Return a bar chart of listing counts by NYC borough."""
    column = "neighbourhood_group"
    validate_required_columns(dataframe, (column,), context="Listing-count chart")
    counts = dataframe[column].value_counts()
    figure, axis = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=axis, color="#f0a202")
    axis.set(title="Listings by Borough", xlabel="Borough", ylabel="Number of listings")
    axis.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    return figure


def plot_top_neighbourhoods(dataframe: pd.DataFrame, *, limit: int = 10) -> Figure:
    """Return the highest-priced neighbourhoods by average nightly price."""
    validate_required_columns(
        dataframe,
        ("neighbourhood", TARGET_COLUMN),
        context="Neighbourhood price chart",
    )
    averages = (
        dataframe.groupby("neighbourhood")[TARGET_COLUMN]
        .mean()
        .nlargest(limit)
        .sort_values()
    )
    figure, axis = plt.subplots(figsize=(9, 6))
    averages.plot(kind="barh", ax=axis, color="#147d92")
    axis.set(title=f"Top {limit} Neighbourhoods by Average Price", xlabel="Average price ($)")
    figure.tight_layout()
    return figure


def plot_price_scatter(dataframe: pd.DataFrame, x_column: str, *, title: str) -> Figure:
    """Return a semi-transparent scatter plot of a numeric field against price."""
    validate_required_columns(
        dataframe, (x_column, TARGET_COLUMN), context="Price scatter plot"
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(dataframe[x_column], dataframe[TARGET_COLUMN], alpha=0.25, color="#147d92")
    axis.set(title=title, xlabel=x_column.replace("_", " ").title(), ylabel="Price ($)")
    figure.tight_layout()
    return figure


def plot_correlation_heatmap(dataframe: pd.DataFrame) -> Figure:
    """Return a correlation heatmap for numeric listing attributes."""
    correlation = dataframe.select_dtypes(include="number").corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    figure.colorbar(image, ax=axis, label="Correlation")
    axis.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
    axis.set_yticks(range(len(correlation.columns)), correlation.columns)
    axis.set_title("Numeric Feature Correlations")
    figure.tight_layout()
    return figure


def plot_listing_map(dataframe: pd.DataFrame) -> object:
    """Return an interactive map of listings coloured by nightly price."""
    validate_required_columns(
        dataframe,
        ("latitude", "longitude", TARGET_COLUMN, "name", "room_type", "neighbourhood_group"),
        context="Listing map",
    )
    return px.scatter_map(
        dataframe,
        lat="latitude",
        lon="longitude",
        color=TARGET_COLUMN,
        hover_name="name",
        hover_data=["room_type", "neighbourhood_group"],
        color_continuous_scale="Teal",
        zoom=9,
        height=600,
        title="Airbnb Listings Across New York City",
    )
