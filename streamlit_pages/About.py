"""Project architecture and reproducibility notes."""

from __future__ import annotations

import streamlit as st

st.title("Project Architecture")
st.markdown(
    """
```text
data/processed/clean_airbnb.csv
        |
        +--> Streamlit analytics pages

models/airbnb_price_model.pkl
        |
        +--> price prediction and SHAP explanations
```
"""
)
st.subheader("Current Model")
st.markdown(
    """
The saved model is tuned XGBoost trained on `log1p(price)` and evaluated in nightly
dollars after inverse transformation.

| Metric | Holdout value |
| --- | ---: |
| MAE | `$30.27` |
| RMSE | `$43.53` |
| R2 | `0.581` |

These results make the app useful as a baseline estimator for typical NYC listings,
but not as a high-precision pricing engine.
"""
)
st.subheader("Local Run")
st.code("python -m pip install -r requirements.txt\n./run_local.sh")
