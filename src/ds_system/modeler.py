"""Compare honest classification baselines and candidate models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from ds_system.feature_engineering import (
    DEFAULT_TARGET_COLUMN,
    MODEL_FEATURES,
    build_feature_policy,
    build_model_pipeline,
)


DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_SPLITS = 5
DEFAULT_PRIMARY_METRIC = "balanced_accuracy"
METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
)


class ModelingError(ValueError):
    """Raised when a safe model comparison cannot be completed."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise ModelingError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelingError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise ModelingError(f"{description} must be a JSON object")
    return value


def build_model_pipelines(random_state: int = DEFAULT_RANDOM_STATE) -> dict[str, Pipeline]:
    """Return the baseline and candidates with identical preprocessing structure."""

    return {
        "dummy_prior": build_model_pipeline(DummyClassifier(strategy="prior")),
        "logistic_regression": build_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=random_state)
        ),
        "random_forest": build_model_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=1,
            )
        ),
    }


def _scoring() -> dict[str, Any]:
    return {
        "accuracy": make_scorer(accuracy_score),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }


def _training_frame(
    dataframe: pd.DataFrame,
    project_root: Path,
    *,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    card = _read_json(project_root / "artifacts" / "dataset_card.json", "dataset card")
    manifest = _read_json(
        project_root / "artifacts" / "split_manifest.json", "split manifest"
    )
    audit = _read_json(project_root / "artifacts" / "audit_report.json", "audit report")
    if target_column not in dataframe.columns:
        raise ModelingError(f"Target column {target_column!r} is missing")
    if card.get("rows") != len(dataframe):
        raise ModelingError("Dataset card row count does not match dataframe")
    if manifest.get("dataset_card_sha256") != card.get("sha256"):
        raise ModelingError("Split manifest does not reference the current dataset")
    if audit.get("verdict") == "STOP" or not audit.get("split_integrity", {}).get("valid"):
        raise ModelingError("Modeling is blocked by the audit or split-integrity contract")

    positions = manifest.get("train_row_positions")
    if not isinstance(positions, list) or not positions:
        raise ModelingError("Split manifest does not contain training positions")
    if any(not isinstance(position, int) or not 0 <= position < len(dataframe) for position in positions):
        raise ModelingError("Split manifest contains invalid training positions")
    train = dataframe.iloc[positions].copy(deep=True)
    if train[target_column].isna().any() or train[target_column].nunique() < 2:
        raise ModelingError("Training data cannot support binary classification")
    return train[list(MODEL_FEATURES)], train[target_column], manifest


def compare_models(
    dataframe: pd.DataFrame,
    project_root: Path | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    cv_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    primary_metric: str = DEFAULT_PRIMARY_METRIC,
) -> dict[str, Any]:
    """Compare models using training-only stratified CV and write a report."""

    if cv_splits < 2:
        raise ModelingError("cv_splits must be at least 2")
    if primary_metric not in METRIC_NAMES:
        raise ModelingError(f"Unsupported primary metric: {primary_metric}")

    root = project_root or Path(__file__).resolve().parents[2]
    policy = build_feature_policy(dataframe, root, target_column=target_column)
    features, target, manifest = _training_frame(
        dataframe, root, target_column=target_column
    )
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )
    scoring = _scoring()
    model_reports: dict[str, Any] = {}
    model_pipelines = build_model_pipelines(random_state)
    for model_name, pipeline in model_pipelines.items():
        scores = cross_validate(
            pipeline,
            features,
            target,
            scoring=scoring,
            cv=cv,
            return_train_score=False,
            error_score="raise",
            n_jobs=1,
        )
        model_reports[model_name] = {
            "estimator": type(pipeline.named_steps["model"]).__name__,
            "metrics": {
                metric: {
                    "mean": float(np.mean(scores[f"test_{metric}"])),
                    "std": float(np.std(scores[f"test_{metric}"])),
                }
                for metric in METRIC_NAMES
            },
        }

    selected_model = max(
        model_reports,
        key=lambda name: model_reports[name]["metrics"][primary_metric]["mean"],
    )
    report = {
        "stage": "modeling",
        "status": "success",
        "dataset_card_sha256": policy["dataset_card_sha256"],
        "target_column": target_column,
        "training_rows": int(len(features)),
        "holdout_rows": int(len(manifest.get("holdout_row_positions", []))),
        "feature_policy": policy,
        "cv": {
            "procedure": "StratifiedKFold",
            "n_splits": cv_splits,
            "shuffle": True,
            "random_state": random_state,
            "training_only": True,
        },
        "primary_metric": primary_metric,
        "models": model_reports,
        "selected_model": selected_model,
        "holdout_evaluation": "not_run",
    }
    report_path = root / "artifacts" / "model_comparison.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    from ds_system.loader import load_titanic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_root or Path(__file__).resolve().parents[2]
    dataframe, _ = load_titanic(root)
    report = compare_models(dataframe, root)
    print(
        json.dumps(
            {
                "status": report["status"],
                "selected_model": report["selected_model"],
                "primary_metric": report["primary_metric"],
                "model_comparison": "artifacts/model_comparison.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
