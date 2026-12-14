import json
from pathlib import Path

from ds_system.modeler import METRIC_NAMES
from ds_system.reporter import build_final_reports


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_artifacts(project_root: Path) -> None:
    artifacts = project_root / "artifacts"
    artifacts.mkdir(parents=True)
    dataset_hash = "test-dataset-hash"
    _write_json(
        artifacts / "dataset_card.json",
        {
            "dataset_name": "Test Titanic",
            "target_column": "Survived",
            "rows": 10,
            "columns": 8,
            "sha256": dataset_hash,
        },
    )
    _write_json(
        artifacts / "split_manifest.json",
        {"train_rows": 8, "holdout_rows": 2, "random_state": 42},
    )
    _write_json(artifacts / "audit_report.json", {"verdict": "FIX-FIRST"})
    _write_json(
        artifacts / "eda_report.json",
        {
            "class_balance": {"0": {"rate": 0.6}, "1": {"rate": 0.4}},
            "missingness": {"Age": {"count": 1, "rate": 0.125}},
        },
    )
    _write_json(
        artifacts / "feature_policy.json",
        {
            "numeric_features": ["Pclass", "Age"],
            "categorical_features": ["Sex"],
        },
    )
    metrics = {metric: {"mean": 0.7, "std": 0.01} for metric in METRIC_NAMES}
    _write_json(
        artifacts / "model_comparison.json",
        {
            "primary_metric": "balanced_accuracy",
            "selected_model": "random_forest",
            "models": {
                "dummy_prior": {"metrics": metrics},
                "logistic_regression": {"metrics": metrics},
                "random_forest": {"metrics": metrics},
            },
        },
    )
    _write_json(
        artifacts / "critic_report.json",
        {"verdict": "GO", "checks": [{"name": "pipeline", "status": "passed"}]},
    )
    _write_json(
        artifacts / "holdout_evaluation.json",
        {
            "status": "success",
            "dataset_card_sha256": dataset_hash,
            "selected_model": "random_forest",
            "holdout_used_for_selection": False,
            "metrics": {metric: 0.65 for metric in METRIC_NAMES},
        },
    )


def test_reporting_uses_validated_artifacts(tmp_path: Path) -> None:
    _write_artifacts(tmp_path)

    paths = build_final_reports(tmp_path)

    final_report = (tmp_path / paths["final_report"]).read_text(encoding="utf-8")
    video_script = (tmp_path / paths["video_script"]).read_text(encoding="utf-8")
    assert "Final hold-out evaluation" in final_report
    assert "Cross-validation" in final_report
    assert "hold-out set" in video_script
    assert (tmp_path / "reports" / "final_report.md").is_file()
    assert (tmp_path / "reports" / "video_script.md").is_file()
