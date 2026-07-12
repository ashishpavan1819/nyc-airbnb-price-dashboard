# Data

Place the source Airbnb CSV at `data/raw/AB_NYC_2019.csv`.

Generated cleaned data is written to `data/processed/clean_airbnb.csv` by:

```bash
python -m src.preprocess
```

Dataset files are excluded from version control. This keeps the repository lightweight and makes data provenance explicit.
