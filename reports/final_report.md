# Titanic Multi-Agent Data Science Report

## Executive summary

The workflow predicts Titanic survival from the supplied Kaggle training data. The selected model was `random_forest`, chosen using training-only 5-fold stratified cross-validation with `balanced_accuracy` as the predeclared primary metric. The final hold-out evaluation was run once after the critic returned `GO`.

The final hold-out balanced accuracy was **0.773**, with ROC-AUC **0.838** and F1 **0.715**.

## Dataset and split

- Dataset: Kaggle Titanic training data
- Rows: 891; columns: 12
- Target: `Survived`
- Dataset SHA-256: `7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f`
- Stratified training rows: 712
- Untouched hold-out rows: 179
- Random seed: 42

The raw CSV is intentionally not redistributed in this repository. Reproduce the experiment by obtaining the Kaggle file and placing it at `data/raw/kaggle_titanic_train.csv`.

## Leakage and validation controls

- The split was created before fitting transformations.
- Identifier-like and high-missingness fields were excluded explicitly in the feature policy.
- Imputation, missing indicators, scaling, and one-hot encoding are inside the scikit-learn pipeline.
- Cross-validation uses `StratifiedKFold` and never fits on the hold-out rows.
- The validation critic returned `GO` with 6 checks.
- The final model was fit on training rows only and evaluated once on the hold-out.

## Exploratory findings

EDA is descriptive and uses training rows only. The training target distribution was 61.7% non-survivors and 38.3% survivors.

Missingness observed in training rows:

- `Age`: 19.2% (137 rows)
- `Cabin`: 77.5% (552 rows)
- `Embarked`: 0.3% (2 rows)

These observations are not presented as hold-out evidence and were not used to tune against the hold-out set.

## Feature policy and preprocessing

Numeric features: `Pclass, Age, SibSp, Parch, Fare`.

Categorical features: `Sex, Embarked`.

The pipeline fits median numeric imputation with missing indicators, standard scaling, most-frequent categorical imputation, and unknown-safe one-hot encoding inside each training fold.

## Model comparison

Primary metric: `balanced_accuracy`. All values below are training-only cross-validation means and standard deviations.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| dummy_prior | 0.617 ± 0.003 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.003 |
| logistic_regression | 0.794 ± 0.025 | 0.776 ± 0.022 | 0.747 ± 0.046 | 0.703 ± 0.028 | 0.724 ± 0.027 | 0.849 ± 0.009 | 0.824 ± 0.022 |
| random_forest | 0.815 ± 0.008 | 0.792 ± 0.012 | 0.797 ± 0.029 | 0.696 ± 0.044 | 0.742 ± 0.017 | 0.867 ± 0.012 | 0.840 ± 0.017 |

## Final hold-out evaluation

The hold-out was not used for feature selection, preprocessing fitting, hyperparameter tuning, or model selection.

| Metric | Hold-out value |
|---|---:|
| accuracy | 0.804 |
| balanced_accuracy | 0.773 |
| precision | 0.815 |
| recall | 0.638 |
| f1 | 0.715 |
| roc_auc | 0.838 |
| pr_auc | 0.813 |

## Limitations

- This is a small historical dataset, so estimates can vary across samples.
- The first model excludes `Name`, `Ticket`, and `Cabin`; richer feature engineering would require new training-only decisions and a new validation cycle.
- A single hold-out estimate should not be treated as a guarantee of future performance.
- Kaggle redistribution permissions should be checked before sharing the raw CSV.

## Reproducibility

Run the complete staged workflow with:

```bash
PYTHONPATH=src .venv/bin/python -m ds_system.run_pipeline
```

The authoritative stage code is under `src/ds_system/`, and the corresponding skills are under `skills/`. Machine-readable evidence is stored under `artifacts/`.
