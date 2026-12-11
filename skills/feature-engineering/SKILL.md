---
name: ds-feature-engineering
description: Design leakage-safe tabular features and preprocessing that are fitted only within the training pipeline.
---

# Feature engineering

Use an sklearn `Pipeline` and `ColumnTransformer` for imputation, encoding, scaling, and engineered transformations. Fit all learned preprocessing only on training folds through the pipeline.

Do not use target-derived variables, future information, full-dataset aggregates, or manually preprocessed data. Record every feature decision and its evidence in the modeling report.
