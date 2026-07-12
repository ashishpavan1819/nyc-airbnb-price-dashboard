# Architecture

```mermaid
flowchart LR
    Raw["Raw Airbnb CSV"] --> Clean["src.preprocess"]
    Clean --> Processed["Processed CSV"]
    Processed --> Notebooks["Thin notebooks"]
    Processed --> Train["src.train (documented price policy)"]
    Train --> Pipeline["Feature engineering + preprocessing + model"]
    Pipeline --> Artifacts["Local model artifacts"]
    Artifacts --> Predict["src.predict"]
    Artifacts --> Explain["src.explain"]
    Processed --> Dashboard["Streamlit analytics"]
    Predict --> Dashboard
    Explain --> Dashboard
```

The fitted model stores feature engineering, categorical encoding, imputation, and the regressor as one sklearn pipeline. This prevents training-serving skew because every prediction applies the same transformations used during fitting. Analytics use all valid cleaned listings; the training command explicitly filters IQR price outliers by default so rare extreme prices do not dominate the regression objective.
