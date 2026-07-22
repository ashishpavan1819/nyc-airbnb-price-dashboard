"""Overview page for the Airbnb price analytics dashboard."""

from __future__ import annotations

import streamlit as st

from src.config import TARGET_COLUMN
from src.data import load_listings
from src.visualization import plot_price_distribution


@st.cache_data(show_spinner=False)
def load_dashboard_listings():
    """Cache the processed dataset for page-level summaries."""
    return load_listings()


st.title("NYC Airbnb Price Analytics")

try:
    listings = load_dashboard_listings()
except FileNotFoundError as error:
    st.error(str(error))
else:
    first, second, third, fourth = st.columns(4)
    first.metric("Listings", f"{len(listings):,}")
    second.metric("Median price", f"${listings[TARGET_COLUMN].median():.0f}")
    third.metric("Average price", f"${listings[TARGET_COLUMN].mean():.0f}")
    fourth.metric("Boroughs", listings["neighbourhood_group"].nunique())

    left, right = st.columns((1.5, 1))
    with left:
        st.pyplot(plot_price_distribution(listings), width="stretch")
    with right:
        st.subheader("Price by room type")
        summary = (
            listings.groupby("room_type", observed=True)[TARGET_COLUMN]
            .agg(["count", "median", "mean"])
            .round(1)
            .sort_values("median", ascending=False)
        )
        st.dataframe(summary, width="stretch")
