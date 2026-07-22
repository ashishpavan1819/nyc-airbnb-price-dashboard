"""Interactive exploratory analysis page."""

from __future__ import annotations

import streamlit as st

from src.data import load_listings
from src.visualization import (
    plot_average_price_by_category,
    plot_correlation_heatmap,
    plot_listing_count_by_borough,
    plot_listing_map,
    plot_price_scatter,
    plot_top_neighbourhoods,
)


@st.cache_data(show_spinner=False)
def load_dashboard_listings():
    """Load processed listings once per dashboard session."""
    return load_listings()


st.title("Market Analytics")

try:
    listings = load_dashboard_listings()
except FileNotFoundError as error:
    st.error(str(error))
else:
    selected_boroughs = st.multiselect(
        "Boroughs",
        options=sorted(listings["neighbourhood_group"].dropna().unique()),
        default=sorted(listings["neighbourhood_group"].dropna().unique()),
    )
    filtered = listings.loc[listings["neighbourhood_group"].isin(selected_boroughs)].copy()

    if filtered.empty:
        st.info("Select at least one borough to view market analytics.")
    else:
        first, second = st.columns(2)
        with first:
            st.pyplot(
                plot_average_price_by_category(
                    filtered,
                    "neighbourhood_group",
                    title="Average Airbnb Price by Borough",
                ),
                width="stretch",
            )
        with second:
            st.pyplot(plot_listing_count_by_borough(filtered), width="stretch")

        first, second = st.columns(2)
        with first:
            st.pyplot(plot_top_neighbourhoods(filtered), width="stretch")
        with second:
            st.pyplot(
                plot_price_scatter(
                    filtered,
                    "number_of_reviews",
                    title="Reviews and Nightly Price",
                ),
                width="stretch",
            )

        st.pyplot(plot_correlation_heatmap(filtered), width="stretch")
        st.plotly_chart(
            plot_listing_map(filtered.sample(n=min(5_000, len(filtered)), random_state=42)),
            width="stretch",
        )
