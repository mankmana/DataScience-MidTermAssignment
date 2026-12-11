import json
from pathlib import Path

import pandas as pd
import pytest

from ds_system.auditor import AuditError, build_audit_report


def _dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6],
            "Survived": [0, 1, 0, 1, 0, 1],
            "Age": [20, 21, None, 23, 24, 25],
            "Sex": ["female", "male", "female", "male", "female", "male"],
            "Name": ["a", "b", "c", "d", "e", "f"],
        }
    )


def _write_inputs(project_root: Path, dataframe: pd.DataFrame) -> None:
    artifacts = project_root / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "dataset_card.json").write_text(
        json.dumps(
            {
                "target_column": "Survived",
                "rows": len(dataframe),
                "column_names": list(dataframe.columns),
                "sha256": "dataset-hash",
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset_card_sha256": "dataset-hash",
                "row_identifier": "PassengerId",
                "total_rows": len(dataframe),
                "train_row_positions": [0, 1, 2, 3],
                "holdout_row_positions": [4, 5],
                "train_row_ids": [1, 2, 3, 4],
                "holdout_row_ids": [5, 6],
            }
        ),
        encoding="utf-8",
    )


def test_audit_records_findings_and_requires_explicit_decisions(tmp_path: Path) -> None:
    dataframe = _dataframe()
    before = dataframe.copy(deep=True)
    _write_inputs(tmp_path, dataframe)

    report = build_audit_report(dataframe, project_root=tmp_path)

    assert report["verdict"] == "FIX-FIRST"
    assert report["missingness"]["Age"]["count"] == 1
    assert report["split_integrity"]["valid"] is True
    assert "PassengerId" in {
        finding["column"] for finding in report["identifier_like_columns"]
    }
    assert (tmp_path / "artifacts" / "audit_report.json").is_file()
    assert json.loads(
        (tmp_path / "artifacts" / "audit_report.json").read_text(encoding="utf-8")
    ) == report
    pd.testing.assert_frame_equal(dataframe, before)


def test_audit_flags_post_outcome_and_target_duplicate(tmp_path: Path) -> None:
    dataframe = _dataframe().assign(alive=["no", "yes", "no", "yes", "no", "yes"])
    dataframe["target_copy"] = dataframe["Survived"]
    _write_inputs(tmp_path, dataframe)
    card = json.loads(
        (tmp_path / "artifacts" / "dataset_card.json").read_text(encoding="utf-8")
    )
    card["column_names"] = list(dataframe.columns)
    (tmp_path / "artifacts" / "dataset_card.json").write_text(
        json.dumps(card), encoding="utf-8"
    )

    report = build_audit_report(dataframe, project_root=tmp_path)

    assert "target_copy" in report["target_duplicate_columns"]
    assert report["post_outcome_columns"][0]["column"] == "alive"
    assert report["verdict"] == "FIX-FIRST"


def test_audit_stops_on_split_overlap(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_inputs(tmp_path, dataframe)
    manifest_path = tmp_path / "artifacts" / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["holdout_row_positions"] = [3, 5]
    manifest["holdout_row_ids"] = [4, 6]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = build_audit_report(dataframe, project_root=tmp_path)

    assert report["verdict"] == "STOP"
    assert report["split_integrity"]["valid"] is False
    assert any("overlap" in reason for reason in report["stop_reasons"])


def test_audit_requires_split_manifest(tmp_path: Path) -> None:
    dataframe = _dataframe()
    (tmp_path / "artifacts").mkdir(parents=True)
    (tmp_path / "artifacts" / "dataset_card.json").write_text(
        json.dumps(
            {
                "target_column": "Survived",
                "rows": len(dataframe),
                "column_names": list(dataframe.columns),
                "sha256": "dataset-hash",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AuditError, match="split manifest not found"):
        build_audit_report(dataframe, project_root=tmp_path)
