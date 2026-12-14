---
name: ds-modeling
description: Train honest classification baselines and candidate models with stratified cross-validation and multiple metrics.
---

# Modeling

Create the stratified train/hold-out split before fitting transformations. Use a `DummyClassifier` baseline and at least two meaningful candidate models. Evaluate candidates with the same `StratifiedKFold` procedure and fixed random seed.

Every imputation, encoding, scaling, and feature-engineering operation must be inside a scikit-learn `Pipeline` and `ColumnTransformer`. These transformations must be fit separately inside each cross-validation training fold; never fit them on the full dataset before validation. Keep the hold-out set untouched until the separate final evaluation stage.

Report accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, and PR-AUC when defined. Select the model using training-only cross-validation and a predeclared primary metric; do not optimize against the hold-out set.
