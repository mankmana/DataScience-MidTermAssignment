import json
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from ds_system.modeler import METRIC_NAMES, build_model_pipelines, compare_models


def _dataframe(rows: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": range(1, rows + 1),
            "Survived": [index % 2 for index in range(rows)],
            "Pclass": [1 + index % 3 for index in range(rows)],
            "Age": [None if index == 0 else 18 + index % 40 for index in range(rows)],
            "SibSp": [index % 2 for index in range(rows)],
            "Parch": [(index + 1) % 2 for index in range(rows)],
            "Fare": [10.0 + index for index in range(rows)],
            "Sex": ["female" if index % 2 else "male" for index in range(rows)],
            "Embarked": [None if index == 1 else ("S" if index % 2 else "C") for index in range(rows)],
            "Name": [f"Passenger {index}" for index in range(rows)],
            "Ticket": [f"TICKET-{index % 5}" for index in range(rows)],
            "Cabin": [None] * rows,
        }
    )


def _write_contract_artifacts(project_root: Path, rows: int) -> None:
    artifacts = project_root / "artifacts"
    artifacts.mkdir(parents=True)
    card = {
        "dataset_name": "test",
        "target_column": "Survived",
        "rows": rows,
        "sha256": "test-dataset-hash",
    }
    audit = {
        "verdict": "FIX-FIRST",
        "dataset_card_sha256": "test-dataset-hash",
        "split_integrity": {"valid": True},
    }
    manifest = {
        "dataset_card_sha256": "test-dataset-hash",
        "train_row_positions": list(range(24)),
        "holdout_row_positions": list(range(24, rows)),
    }
    (artifacts / "dataset_card.json").write_text(json.dumps(card), encoding="utf-8")
    (artifacts / "audit_report.json").write_text(json.dumps(audit), encoding="utf-8")
    (artifacts / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_model_pipelines_include_baseline_and_candidates() -> None:
    pipelines = build_model_pipelines()

    assert set(pipelines) == {"dummy_prior", "logistic_regression", "random_forest"}
    assert all(isinstance(pipeline, Pipeline) for pipeline in pipelines.values())


def test_compare_models_uses_training_only_cv_and_persists_report(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_contract_artifacts(tmp_path, len(dataframe))

    report = compare_models(dataframe, tmp_path, cv_splits=3)

    assert report["training_rows"] == 24
    assert report["holdout_rows"] == 6
    assert report["holdout_evaluation"] == "not_run"
    assert report["cv"]["training_only"] is True
    assert report["selected_model"] in report["models"]
    for model_report in report["models"].values():
        assert set(model_report["metrics"]) == set(METRIC_NAMES)
        assert all("mean" in model_report["metrics"][metric] for metric in METRIC_NAMES)

    saved = json.loads(
        (tmp_path / "artifacts" / "model_comparison.json").read_text(encoding="utf-8")
    )
    assert saved == report
