"""Evaluate the selected model once on the untouched Titanic hold-out set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ds_system.feature_engineering import DEFAULT_TARGET_COLUMN, MODEL_FEATURES
from ds_system.modeler import DEFAULT_RANDOM_STATE, build_model_pipelines


class HoldoutEvaluationError(ValueError):
    """Raised when the final hold-out evaluation contract is not satisfied."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise HoldoutEvaluationError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HoldoutEvaluationError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise HoldoutEvaluationError(f"{description} must be a JSON object")
    return value


def _positions(manifest: dict[str, Any], key: str, rows: int) -> list[int]:
    values = manifest.get(key)
    if not isinstance(values, list) or not values:
        raise HoldoutEvaluationError(f"Split manifest does not contain {key}")
    if any(not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < rows for value in values):
        raise HoldoutEvaluationError(f"Split manifest contains invalid positions in {key}")
    return values


def _finite(value: float) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise HoldoutEvaluationError("Hold-out metric is not finite")
    return converted


def evaluate_holdout(
    dataframe: pd.DataFrame,
    project_root: Path | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    expected_model: str = "random_forest",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Fit the selected pipeline on training rows and evaluate it once on hold-out rows."""

    root = project_root or Path(__file__).resolve().parents[2]
    artifacts = root / "artifacts"
    card = _read_json(artifacts / "dataset_card.json", "dataset card")
    manifest = _read_json(artifacts / "split_manifest.json", "split manifest")
    critic = _read_json(artifacts / "critic_report.json", "critic report")
    comparison = _read_json(artifacts / "model_comparison.json", "model comparison")
    evaluation_path = artifacts / "holdout_evaluation.json"
    if evaluation_path.exists():
        existing = _read_json(evaluation_path, "hold-out evaluation")
        if existing.get("status") == "success" and existing.get("evaluation_count") == 1:
            return existing
        raise HoldoutEvaluationError("Existing hold-out evaluation is invalid; refusing to overwrite it")
    if critic.get("verdict") != "GO" or critic.get("holdout_authorized") is not True:
        raise HoldoutEvaluationError("Hold-out evaluation requires a critic GO verdict")
    if comparison.get("holdout_evaluation") != "not_run":
        raise HoldoutEvaluationError("Model comparison does not identify the hold-out as unused")
    if target_column not in dataframe.columns:
        raise HoldoutEvaluationError(f"Target column {target_column!r} is missing")
    if card.get("target_column") != target_column or card.get("rows") != len(dataframe):
        raise HoldoutEvaluationError("Dataset card does not match the evaluation dataframe")
    if manifest.get("dataset_card_sha256") != card.get("sha256"):
        raise HoldoutEvaluationError("Split manifest does not reference the current dataset")
    if comparison.get("dataset_card_sha256") != card.get("sha256"):
        raise HoldoutEvaluationError("Model comparison does not reference the current dataset")

    train_positions = _positions(manifest, "train_row_positions", len(dataframe))
    holdout_positions = _positions(manifest, "holdout_row_positions", len(dataframe))
    if set(train_positions).intersection(holdout_positions):
        raise HoldoutEvaluationError("Training and hold-out positions overlap")
    if set(train_positions).union(holdout_positions) != set(range(len(dataframe))):
        raise HoldoutEvaluationError("Training and hold-out positions do not cover the dataset")

    selected_model = comparison.get("selected_model")
    if selected_model != expected_model:
        raise HoldoutEvaluationError(
            f"Expected selected model {expected_model!r}, got {selected_model!r}"
        )
    pipelines = build_model_pipelines(random_state)
    if selected_model not in pipelines:
        raise HoldoutEvaluationError(f"Selected model {selected_model!r} is not available")
    if not set(MODEL_FEATURES).issubset(dataframe.columns):
        raise HoldoutEvaluationError("Required model features are missing from the dataframe")

    train = dataframe.iloc[train_positions]
    holdout = dataframe.iloc[holdout_positions]
    features = list(MODEL_FEATURES)
    pipeline = pipelines[selected_model]
    pipeline.fit(train[features], train[target_column])
    predictions = pipeline.predict(holdout[features])
    if not hasattr(pipeline, "predict_proba"):
        raise HoldoutEvaluationError("Selected classifier does not expose probabilities")
    probabilities = pipeline.predict_proba(holdout[features])
    classes = list(pipeline.named_steps["model"].classes_)
    if 1 not in classes:
        raise HoldoutEvaluationError("Titanic evaluation requires a positive class labeled 1")
    positive_probability = probabilities[:, classes.index(1)]
    actual = holdout[target_column]
    metrics = {
        "accuracy": _finite(accuracy_score(actual, predictions)),
        "balanced_accuracy": _finite(balanced_accuracy_score(actual, predictions)),
        "precision": _finite(precision_score(actual, predictions, zero_division=0)),
        "recall": _finite(recall_score(actual, predictions, zero_division=0)),
        "f1": _finite(f1_score(actual, predictions, zero_division=0)),
        "roc_auc": _finite(roc_auc_score(actual, positive_probability)),
        "pr_auc": _finite(average_precision_score(actual, positive_probability)),
    }
    report = {
        "stage": "holdout_evaluation",
        "status": "success",
        "dataset_card_sha256": card["sha256"],
        "target_column": target_column,
        "selected_model": selected_model,
        "primary_metric": comparison.get("primary_metric"),
        "training_rows": len(train),
        "holdout_rows": len(holdout),
        "metrics": metrics,
        "fit_scope": "selected pipeline fit on training rows only",
        "selection_scope": "model selected before hold-out evaluation using training-only CV",
        "holdout_used_for_selection": False,
        "evaluation_count": 1,
    }
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    from ds_system.loader import load_titanic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_root or Path(__file__).resolve().parents[2]
    dataframe, _ = load_titanic(root)
    report = evaluate_holdout(dataframe, root)
    print(
        json.dumps(
            {
                "status": report["status"],
                "selected_model": report["selected_model"],
                "holdout_rows": report["holdout_rows"],
                "balanced_accuracy": report["metrics"]["balanced_accuracy"],
                "holdout_evaluation": "artifacts/holdout_evaluation.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
