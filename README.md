# NYC Airbnb Price Web App

A Streamlit web app for exploring NYC Airbnb listings and estimating nightly prices
from a prebuilt model artifact.

The repository is now web-app only. The previous standalone Python training,
preprocessing, notebook, and test workflow has been removed.

## What It Includes

- Multi-page Streamlit dashboard in `app.py` and `streamlit_pages/`.
- Prediction, charting, and explainability helpers used by the web app.
- Processed-data and model-artifact placeholders with local artifact paths.
- Runtime-only dependency list in `requirements.txt`.

## Project Structure

```text
airbnb-price-prediction/
├── app.py
├── streamlit_pages/
├── src/
├── data/
│   └── processed/
├── models/
├── visuals/
└── requirements.txt
```

See [the architecture notes](docs/architecture.md) for the web-app flow.

## Local Setup

1. Create and activate a virtual environment.
2. Install runtime dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Add the required local artifacts:

   ```text
   data/processed/clean_airbnb.csv
   models/airbnb_price_model.pkl
   ```

4. Launch the dashboard:

   ```bash
   ./run_local.sh
   ```

   The dashboard opens at `http://localhost:8501`. Set `PORT=8502` before the
   command to use a different local port.

## Current Model

The bundled local artifact was trained separately as tuned XGBoost on
`log1p(price)` and predicts nightly dollars after inverse transformation.

| Metric | Holdout value |
| --- | ---: |
| MAE | `$30.27` |
| RMSE | `$43.53` |
| R2 | `0.581` |

This app is best understood as a practical baseline estimator for typical NYC
listings. It is not a high-precision pricing engine because listing metadata
cannot fully capture quality, amenities, photos, seasonality, host reputation,
or event-driven demand.

## Data and Artifacts

Generated data, raw data, ZIP files, model files, and cached visual assets are
excluded from Git. Keep `clean_airbnb.csv` and `airbnb_price_model.pkl` locally
when running the web app.

## License

See [LICENSE](LICENSE).
