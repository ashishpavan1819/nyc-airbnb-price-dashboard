"""Price prediction page backed by the persisted sklearn pipeline."""

from __future__ import annotations

import streamlit as st

from src.predict import predict_listing
from src.train import load_training_data


@st.cache_data(show_spinner=False)
def load_options():
    """Load select-box options from the processed dataset."""
    listings = load_training_data()
    return listings[["neighbourhood_group", "neighbourhood"]].drop_duplicates()


st.title("Price Estimate")

try:
    location_options = load_options()
except FileNotFoundError as error:
    st.error(str(error))
else:
    left, right = st.columns(2)
    with left:
        borough = st.selectbox(
            "Borough", options=sorted(location_options["neighbourhood_group"].unique())
        )
        neighbourhoods = sorted(
            location_options.loc[
                location_options["neighbourhood_group"].eq(borough), "neighbourhood"
            ].unique()
        )
        neighbourhood = st.selectbox("Neighbourhood", options=neighbourhoods)
        room_type = st.selectbox(
            "Room type", options=["Entire home/apt", "Private room", "Shared room"]
        )
        minimum_nights = st.number_input("Minimum nights", min_value=1, value=2, step=1)
        availability_365 = st.number_input(
            "Availability (days per year)", min_value=0, max_value=365, value=180, step=1
        )
    with right:
        latitude = st.number_input("Latitude", value=40.7306, format="%.5f")
        longitude = st.number_input("Longitude", value=-73.9352, format="%.5f")
        number_of_reviews = st.number_input("Number of reviews", min_value=0, value=10, step=1)
        reviews_per_month = st.number_input(
            "Reviews per month", min_value=0.0, value=0.8, step=0.1
        )
        host_listings = st.number_input(
            "Host listing count", min_value=1, value=1, step=1
        )

    if st.button("Estimate nightly price", type="primary", width="stretch"):
        listing = {
            "neighbourhood_group": borough,
            "neighbourhood": neighbourhood,
            "latitude": latitude,
            "longitude": longitude,
            "room_type": room_type,
            "minimum_nights": minimum_nights,
            "number_of_reviews": number_of_reviews,
            "reviews_per_month": reviews_per_month,
            "calculated_host_listings_count": host_listings,
            "availability_365": availability_365,
        }
        try:
            estimate = predict_listing(listing)
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
        else:
            st.metric("Estimated nightly price", f"${estimate:,.0f}")
