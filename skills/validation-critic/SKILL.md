---
name: ds-validation-critic
description: Independently check a data-science workflow for leakage, invalid evaluation, overfitting, and reproducibility failures.
---

# Validation critic

Review the dataset card, split manifest, pipeline definition, model comparison, and run metadata. Verify that the hold-out set was not used for preprocessing, feature selection, hyperparameter tuning, or repeated model selection.

Check that baselines exist, metrics are computed consistently, class imbalance is considered, and the selected model is supported by training-only evidence. Return exactly one verdict: `GO`, `FIX-FIRST`, or `STOP`, with evidence and corrective actions.

Write the machine-readable review to `artifacts/critic_report.json`. Use `STOP` for invalid split/provenance evidence or any confirmed hold-out leakage; use `FIX-FIRST` for incomplete or unsupported modeling evidence. A `GO` verdict is a pre-holdout authorization only: the hold-out must still have `holdout_evaluation: "not_run"` until the separate final evaluation stage.
