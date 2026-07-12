"""Model explainability page using cached global SHAP values."""

from __future__ import annotations

import streamlit as st

from src.config import SHAP_FEATURE_IMPORTANCE_PATH, TARGET_COLUMN
from src.explain import (
    compute_shap_values,
    plot_global_feature_importance,
    save_global_feature_importance,
)
from src.predict import load_model
from src.train import load_training_data


st.title("Model Explainability")

if SHAP_FEATURE_IMPORTANCE_PATH.is_file():
    st.image(str(SHAP_FEATURE_IMPORTANCE_PATH), width="stretch")

if st.button("Refresh global explanation", type="secondary"):
    try:
        with st.spinner("Computing SHAP values from a representative sample..."):
            listings = load_training_data()
            model = load_model()
            shap_values = compute_shap_values(
                listings.drop(columns=TARGET_COLUMN), model=model, max_samples=100
            )
            save_global_feature_importance(shap_values)
            st.pyplot(plot_global_feature_importance(shap_values), width="stretch")
    except (FileNotFoundError, ImportError, ValueError) as error:
        st.error(str(error))
