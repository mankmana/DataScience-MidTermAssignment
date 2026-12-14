import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ds_system.feature_engineering import build_feature_policy, build_model_pipeline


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
    (artifacts / "dataset_card.json").write_text(json.dumps(card), encoding="utf-8")
    (artifacts / "audit_report.json").write_text(json.dumps(audit), encoding="utf-8")


def test_feature_policy_records_explicit_exclusions(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_contract_artifacts(tmp_path, len(dataframe))

    policy = build_feature_policy(dataframe, tmp_path)

    assert policy["fit_scope"] == "inside each training fold through the model pipeline"
    assert {item["column"] for item in policy["excluded_features"]} == {
        "PassengerId",
        "Name",
        "Ticket",
        "Cabin",
    }
    saved = json.loads(
        (tmp_path / "artifacts" / "feature_policy.json").read_text(encoding="utf-8")
    )
    assert saved == policy


def test_model_pipeline_contains_column_transformer() -> None:
    pipeline = build_model_pipeline(LogisticRegression(max_iter=100))

    assert isinstance(pipeline, Pipeline)
    assert isinstance(pipeline.named_steps["preprocessor"], ColumnTransformer)
    assert pipeline.named_steps["preprocessor"].remainder == "drop"
