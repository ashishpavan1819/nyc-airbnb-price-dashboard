# Web App Architecture

```mermaid
flowchart LR
    Processed["data/processed/clean_airbnb.csv"] --> Pages["Streamlit pages"]
    Model["models/airbnb_price_model.pkl"] --> Predict["src.predict"]
    Model --> Explain["src.explain"]
    Predict --> Pages
    Explain --> Pages
    Pages --> Browser["Local web dashboard"]
```

The app loads a processed listings CSV for dashboard summaries and charts. Price
estimates come from a prebuilt sklearn/XGBoost pipeline stored at
`models/airbnb_price_model.pkl`.

The former standalone Python preprocessing, training, notebook, and test workflow
has been removed from this repository. The remaining Python modules are support
code for the Streamlit web app.
