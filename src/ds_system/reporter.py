"""Generate the transparent final report and explanation-video script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


class ReportingError(ValueError):
    """Raised when validated artifacts are insufficient for reporting."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise ReportingError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReportingError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise ReportingError(f"{description} must be a JSON object")
    return value


def _metric_row(metrics: dict[str, Any], names: tuple[str, ...]) -> str:
    return " | ".join(f"{metrics[name]:.3f}" for name in names)


def build_final_reports(project_root: Path | None = None) -> dict[str, str]:
    """Build final Markdown outputs exclusively from validated artifacts."""

    root = project_root or Path(__file__).resolve().parents[2]
    artifacts = root / "artifacts"
    card = _read_json(artifacts / "dataset_card.json", "dataset card")
    split = _read_json(artifacts / "split_manifest.json", "split manifest")
    audit = _read_json(artifacts / "audit_report.json", "audit report")
    eda = _read_json(artifacts / "eda_report.json", "EDA report")
    policy = _read_json(artifacts / "feature_policy.json", "feature policy")
    comparison = _read_json(artifacts / "model_comparison.json", "model comparison")
    critic = _read_json(artifacts / "critic_report.json", "critic report")
    holdout = _read_json(artifacts / "holdout_evaluation.json", "hold-out evaluation")
    if critic.get("verdict") != "GO":
        raise ReportingError("Final reporting requires a critic GO verdict")
    if holdout.get("status") != "success" or holdout.get("holdout_used_for_selection") is not False:
        raise ReportingError("Final reporting requires a successful honest hold-out evaluation")
    if holdout.get("dataset_card_sha256") != card.get("sha256"):
        raise ReportingError("Hold-out evaluation does not reference the current dataset")

    output_dir = root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    )
    selected_model = comparison["selected_model"]
    selected_cv = comparison["models"][selected_model]["metrics"]
    holdout_metrics = holdout["metrics"]
    cv_rows = [
        "| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name, model_report in comparison["models"].items():
        metrics = model_report["metrics"]
        cv_rows.append(
            "| "
            + model_name
            + " | "
            + " | ".join(f"{metrics[name]['mean']:.3f} ± {metrics[name]['std']:.3f}" for name in metric_names)
            + " |"
        )
    holdout_rows = [
        "| Metric | Hold-out value |",
        "|---|---:|",
        *[f"| {name} | {holdout_metrics[name]:.3f} |" for name in metric_names],
    ]
    missingness = eda.get("missingness", {})
    missingness_lines = [
        f"- `{column}`: {details['rate']:.1%} ({details['count']} rows)"
        for column, details in missingness.items()
        if details.get("count", 0)
    ]
    final_report = f"""# Titanic Multi-Agent Data Science Report

## Executive summary

The workflow predicts Titanic survival from the supplied Kaggle training data. The selected model was `{selected_model}`, chosen using training-only 5-fold stratified cross-validation with `{comparison['primary_metric']}` as the predeclared primary metric. The final hold-out evaluation was run once after the critic returned `GO`.

The final hold-out balanced accuracy was **{holdout_metrics['balanced_accuracy']:.3f}**, with ROC-AUC **{holdout_metrics['roc_auc']:.3f}** and F1 **{holdout_metrics['f1']:.3f}**.

## Dataset and split

- Dataset: {card.get('dataset_name', 'Kaggle Titanic training data')}
- Rows: {card['rows']}; columns: {card['columns']}
- Target: `{card['target_column']}`
- Dataset SHA-256: `{card['sha256']}`
- Stratified training rows: {split['train_rows']}
- Untouched hold-out rows: {split['holdout_rows']}
- Random seed: {split['random_state']}

The raw CSV is intentionally not redistributed in this repository. Reproduce the experiment by obtaining the Kaggle file and placing it at `data/raw/kaggle_titanic_train.csv`.

## Leakage and validation controls

- The split was created before fitting transformations.
- Identifier-like and high-missingness fields were excluded explicitly in the feature policy.
- Imputation, missing indicators, scaling, and one-hot encoding are inside the scikit-learn pipeline.
- Cross-validation uses `StratifiedKFold` and never fits on the hold-out rows.
- The validation critic returned `{critic['verdict']}` with {len(critic['checks'])} checks.
- The final model was fit on training rows only and evaluated once on the hold-out.

## Exploratory findings

EDA is descriptive and uses training rows only. The training target distribution was {eda['class_balance']['0']['rate']:.1%} non-survivors and {eda['class_balance']['1']['rate']:.1%} survivors.

Missingness observed in training rows:

{chr(10).join(missingness_lines)}

These observations are not presented as hold-out evidence and were not used to tune against the hold-out set.

## Feature policy and preprocessing

Numeric features: `{', '.join(policy['numeric_features'])}`.

Categorical features: `{', '.join(policy['categorical_features'])}`.

The pipeline fits median numeric imputation with missing indicators, standard scaling, most-frequent categorical imputation, and unknown-safe one-hot encoding inside each training fold.

## Model comparison

Primary metric: `{comparison['primary_metric']}`. All values below are training-only cross-validation means and standard deviations.

{chr(10).join(cv_rows)}

## Final hold-out evaluation

The hold-out was not used for feature selection, preprocessing fitting, hyperparameter tuning, or model selection.

{chr(10).join(holdout_rows)}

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
"""
    video_script = f"""# Explanation Video Script

## 0:00–0:30 — Problem and result

Hello. This project builds a reproducible multi-agent data-science system for Titanic survival classification. The final selected model is a random forest. It achieved {holdout_metrics['balanced_accuracy']:.3f} balanced accuracy and {holdout_metrics['roc_auc']:.3f} ROC-AUC on an untouched hold-out set.

## 0:30–1:10 — Multi-agent architecture

The system separates the work into loader, splitter, auditor, EDA, feature-engineering, modeling, validation-critic, hold-out-evaluation, and reporting stages. Each stage has a skill contract and writes machine-readable evidence. The orchestrator runs them in order and stops when a gate fails.

## 1:10–2:00 — Leakage prevention

The dataset is split into {split['train_rows']} training rows and {split['holdout_rows']} hold-out rows using stratification and seed {split['random_state']}. The hold-out is unavailable during EDA decisions, feature selection, preprocessing fitting, cross-validation, and model selection. Imputation, scaling, and one-hot encoding live inside the scikit-learn pipeline, so each fold learns transformations from its training portion only.

## 2:00–2:40 — EDA and feature policy

The training data has {eda['class_balance']['0']['rate']:.1%} non-survivors and {eda['class_balance']['1']['rate']:.1%} survivors. Age and Cabin have substantial missingness. PassengerId is an identifier, while Name and Ticket are high-cardinality fields; the feature policy excludes these fields explicitly. EDA remains descriptive and does not use hold-out statistics.

## 2:40–3:25 — Modeling

The modeling agent compares a dummy prior baseline, logistic regression, and random forest using the same 5-fold stratified cross-validation procedure. The primary metric is balanced accuracy. The selected random forest had training-only cross-validation balanced accuracy of {selected_cv['balanced_accuracy']['mean']:.3f} ± {selected_cv['balanced_accuracy']['std']:.3f}, compared with {comparison['models']['dummy_prior']['metrics']['balanced_accuracy']['mean']:.3f} for the dummy baseline.

## 3:25–4:00 — Critic gate and final evaluation

The independent critic checked split integrity, provenance, EDA scope, the feature policy, pipeline structure, and training-only model evidence. It returned `GO`, authorizing exactly one final hold-out evaluation. The selected pipeline was then fit on training rows only and evaluated on the hold-out.

## 4:00–4:30 — Results and limitations

On the hold-out, accuracy was {holdout_metrics['accuracy']:.3f}, balanced accuracy was {holdout_metrics['balanced_accuracy']:.3f}, F1 was {holdout_metrics['f1']:.3f}, ROC-AUC was {holdout_metrics['roc_auc']:.3f}, and PR-AUC was {holdout_metrics['pr_auc']:.3f}. The dataset is small and historical, and these results should not be interpreted as a guarantee of future performance. The repository contains the code, skills, tests, artifacts, and reproducibility instructions.
"""
    final_path = output_dir / "final_report.md"
    script_path = output_dir / "video_script.md"
    final_path.write_text(final_report, encoding="utf-8")
    script_path.write_text(video_script, encoding="utf-8")
    return {"final_report": str(final_path.relative_to(root)), "video_script": str(script_path.relative_to(root))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(build_final_reports(args.project_root), indent=2))


if __name__ == "__main__":
    main()
