"""Project architecture and reproducibility notes."""

from __future__ import annotations

import streamlit as st

st.title("Project Architecture")
st.markdown(
    """
```text
Raw Airbnb listings
        |
        v
src.preprocess -> data/processed/clean_airbnb.csv
        |
        +--> notebooks and analytics dashboard
        |
        v
src.train -> feature engineering -> preprocessing -> regression model
        |
        +--> models/airbnb_price_model.pkl
        |
        +--> prediction and SHAP explanations
```
"""
)
st.subheader("Reproducibility")
st.code("python -m src.preprocess\npython -m src.train --tune\nstreamlit run app.py")
