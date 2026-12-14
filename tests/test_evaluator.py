import json
from pathlib import Path

import pandas as pd
import pytest

from ds_system.evaluator import HoldoutEvaluationError, evaluate_holdout
from ds_system.feature_engineering import MODEL_FEATURES
from ds_system.modeler import METRIC_NAMES


def _dataframe(rows: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Survived": [index % 2 for index in range(rows)],
            "Pclass": [1 + index % 3 for index in range(rows)],
            "Age": [None if index == 0 else 18 + index % 40 for index in range(rows)],
            "SibSp": [index % 2 for index in range(rows)],
            "Parch": [(index + 1) % 2 for index in range(rows)],
            "Fare": [10.0 + index for index in range(rows)],
            "Sex": ["female" if index % 2 else "male" for index in range(rows)],
            "Embarked": [None if index == 1 else ("S" if index % 2 else "C") for index in range(rows)],
        }
    )


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_artifacts(project_root: Path, rows: int) -> None:
    artifacts = project_root / "artifacts"
    artifacts.mkdir(parents=True)
    dataset_hash = "test-dataset-hash"
    _write_json(
        artifacts / "dataset_card.json",
        {"target_column": "Survived", "rows": rows, "sha256": dataset_hash},
    )
    _write_json(
        artifacts / "split_manifest.json",
        {
            "dataset_card_sha256": dataset_hash,
            "total_rows": rows,
            "train_row_positions": list(range(14)),
            "holdout_row_positions": list(range(14, rows)),
        },
    )
    _write_json(
        artifacts / "critic_report.json",
        {"verdict": "GO", "holdout_authorized": True},
    )
    metrics = {metric: {"mean": 0.7, "std": 0.01} for metric in METRIC_NAMES}
    _write_json(
        artifacts / "model_comparison.json",
        {
            "dataset_card_sha256": dataset_hash,
            "selected_model": "random_forest",
            "primary_metric": "balanced_accuracy",
            "holdout_evaluation": "not_run",
            "models": {"random_forest": {"metrics": metrics}},
        },
    )


def test_holdout_evaluation_fits_only_training_rows(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_artifacts(tmp_path, len(dataframe))

    report = evaluate_holdout(dataframe, tmp_path)

    assert report["selected_model"] == "random_forest"
    assert report["training_rows"] == 14
    assert report["holdout_rows"] == 6
    assert report["holdout_used_for_selection"] is False
    assert report["evaluation_count"] == 1
    assert set(report["metrics"]) == set(METRIC_NAMES)
    assert (tmp_path / "artifacts" / "holdout_evaluation.json").is_file()

    second_report = evaluate_holdout(dataframe, tmp_path)
    assert second_report == report


def test_holdout_evaluation_requires_critic_go(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_artifacts(tmp_path, len(dataframe))
    critic_path = tmp_path / "artifacts" / "critic_report.json"
    critic_path.write_text(json.dumps({"verdict": "FIX-FIRST"}), encoding="utf-8")

    with pytest.raises(HoldoutEvaluationError, match="critic GO"):
        evaluate_holdout(dataframe, tmp_path)


def test_holdout_evaluation_requires_all_model_features(tmp_path: Path) -> None:
    dataframe = _dataframe().drop(columns=[MODEL_FEATURES[0]])
    _write_artifacts(tmp_path, 20)

    with pytest.raises(HoldoutEvaluationError, match="features"):
        evaluate_holdout(dataframe, tmp_path)
