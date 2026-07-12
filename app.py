"""Streamlit entry point for the Airbnb price prediction dashboard."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="NYC Airbnb Price Analytics",
    page_icon=":material/home_work:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Explore": [
        st.Page("streamlit_pages/Home.py", title="Overview", icon=":material/home:"),
        st.Page("streamlit_pages/Analytics.py", title="Analytics", icon=":material/monitoring:"),
    ],
    "Model": [
        st.Page("streamlit_pages/Prediction.py", title="Predict", icon=":material/calculate:"),
        st.Page("streamlit_pages/Explainability.py", title="Explainability", icon=":material/insights:"),
    ],
    "Project": [
        st.Page("streamlit_pages/About.py", title="About", icon=":material/account_tree:"),
    ],
}

navigation = st.navigation(pages)
navigation.run()
