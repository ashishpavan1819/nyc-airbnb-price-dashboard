# NYC Airbnb Price Prediction

An end-to-end machine learning project for estimating New York City Airbnb nightly prices and exploring the market through a Streamlit dashboard.

The project is organized as an application rather than a collection of notebooks: reusable behavior lives in `src`, notebooks only demonstrate workflow stages, and the dashboard calls the same prediction and visualization APIs used during development.

## Highlights

- Clean, validated data pipeline with canonical raw and processed locations.
- Explicit IQR-bounded training population for typical-listing price estimates; analytics retain all valid listings.
- Deterministic feature engineering embedded in the persisted sklearn pipeline.
- Linear Regression, Random Forest, and XGBoost model comparison with optional cross-validated tuning.
- Shared evaluation, prediction, SHAP explainability, and visualization modules.
- Interactive Streamlit analytics and prediction workflow.
- Unit tests for preprocessing, feature engineering, and prediction boundaries.

## Project Structure

```text
airbnb-price-prediction/
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── src/
├── streamlit_pages/
└── tests/
```

See [the architecture notes](docs/architecture.md) for the full data and model flow.

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   python -m pip install -e ".[dev]"
   ```

3. Place `AB_NYC_2019.csv` in `data/raw/`.
4. Build the processed dataset:

   ```bash
   python -m src.preprocess
   ```

5. Train and optionally tune the model:

   ```bash
   python -m src.train --tune
   ```

6. Launch the dashboard:

   ```bash
   ./run_local.sh
   ```

   The dashboard opens at `http://localhost:8501`. Set `PORT=8502` before the
   command to use a different local port.

## Development

Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

Use notebooks from the project root after installing the package in editable mode. They intentionally import from `src` instead of defining business logic inline.

## Data and Artifacts

Raw, processed, and generated model files are deliberately excluded from Git. Follow the guidance in [data/README.md](data/README.md) and [models/README.md](models/README.md) to recreate them locally.

## License

See [LICENSE](LICENSE).
