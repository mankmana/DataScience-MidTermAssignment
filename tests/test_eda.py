import json
from pathlib import Path

import pandas as pd

from ds_system.eda import build_eda_report


def _dataframe(rows: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": range(1, rows + 1),
            "Survived": [index % 2 for index in range(rows)],
            "Pclass": [1 + index % 3 for index in range(rows)],
            "Age": [None if index == 0 else 18 + index % 40 for index in range(rows)],
            "Fare": [10.0 + index for index in range(rows)],
            "Sex": ["female" if index % 2 else "male" for index in range(rows)],
            "Embarked": [None if index == 1 else ("S" if index % 2 else "C") for index in range(rows)],
        }
    )


def _write_contract_artifacts(project_root: Path, rows: int) -> None:
    artifacts = project_root / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "dataset_card.json").write_text(
        json.dumps(
            {
                "target_column": "Survived",
                "rows": rows,
                "sha256": "test-dataset-hash",
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset_card_sha256": "test-dataset-hash",
                "total_rows": rows,
                "train_row_positions": list(range(rows - 4)),
                "holdout_row_positions": list(range(rows - 4, rows)),
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "audit_report.json").write_text(
        json.dumps(
            {
                "verdict": "FIX-FIRST",
                "split_integrity": {"valid": True},
            }
        ),
        encoding="utf-8",
    )


def test_eda_is_training_only_and_writes_report_and_figures(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_contract_artifacts(tmp_path, len(dataframe))

    report = build_eda_report(dataframe, tmp_path)

    assert report["analysis_scope"] == {
        "training_only": True,
        "training_rows": 16,
        "holdout_rows": 4,
        "holdout_used": False,
        "purpose": "descriptive exploration; no model-selection decisions",
    }
    assert report["class_balance"]["0"]["count"] == 8
    assert report["missingness"]["Age"]["count"] == 1
    assert "Sex" in report["group_target_rates"]
    assert len(report["plots"]) == 4
    assert all((tmp_path / path).is_file() for path in report["plots"].values())
    assert (tmp_path / "artifacts" / "eda_report.json").is_file()
    assert (tmp_path / "reports" / "eda_report.md").is_file()

    saved = json.loads(
        (tmp_path / "artifacts" / "eda_report.json").read_text(encoding="utf-8")
    )
    assert saved == report
