# Model Artifacts

Run the training command to create local model artifacts:

```bash
python -m src.train --tune
```

The command writes the fitted pipeline, feature names, model comparison, and training metadata to this directory. Generated artifacts are excluded from version control and should be recreated from the documented data pipeline.
