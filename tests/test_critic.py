import json
from pathlib import Path

from ds_system.critic import run_validation_critic
from ds_system.feature_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from ds_system.modeler import METRIC_NAMES


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_valid_artifacts(project_root: Path) -> None:
    artifacts = project_root / "artifacts"
    artifacts.mkdir(parents=True)
    dataset_hash = "test-dataset-hash"
    _write_json(
        artifacts / "dataset_card.json",
        {"target_column": "Survived", "rows": 10, "sha256": dataset_hash},
    )
    _write_json(
        artifacts / "split_manifest.json",
        {
            "dataset_card_sha256": dataset_hash,
            "total_rows": 10,
            "train_row_positions": list(range(8)),
            "holdout_row_positions": [8, 9],
        },
    )
    _write_json(
        artifacts / "audit_report.json",
        {
            "verdict": "FIX-FIRST",
            "split_integrity": {"valid": True},
            "dataset_card_sha256": dataset_hash,
        },
    )
    _write_json(
        artifacts / "eda_report.json",
        {
            "status": "success",
            "dataset_card_sha256": dataset_hash,
            "analysis_scope": {
                "training_only": True,
                "holdout_used": False,
            },
        },
    )
    _write_json(
        artifacts / "feature_policy.json",
        {
            "status": "success",
            "dataset_card_sha256": dataset_hash,
            "target_column": "Survived",
            "numeric_features": list(NUMERIC_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "excluded_features": [{"column": "PassengerId", "decision": "exclude"}],
            "fit_scope": "inside each training fold through the model pipeline",
            "holdout_policy": "holdout rows are not used for fitting or model selection",
        },
    )
    model_metrics = {
        metric: {"mean": 0.8 if metric == "balanced_accuracy" else 0.7, "std": 0.01}
        for metric in METRIC_NAMES
    }
    baseline_metrics = {
        metric: {"mean": 0.5, "std": 0.0} for metric in METRIC_NAMES
    }
    _write_json(
        artifacts / "model_comparison.json",
        {
            "status": "success",
            "dataset_card_sha256": dataset_hash,
            "target_column": "Survived",
            "training_rows": 8,
            "holdout_rows": 2,
            "cv": {
                "procedure": "StratifiedKFold",
                "n_splits": 5,
                "shuffle": True,
                "random_state": 42,
                "training_only": True,
            },
            "primary_metric": "balanced_accuracy",
            "models": {
                "dummy_prior": {"metrics": baseline_metrics},
                "logistic_regression": {"metrics": model_metrics},
                "random_forest": {"metrics": model_metrics},
            },
            "selected_model": "random_forest",
            "holdout_evaluation": "not_run",
        },
    )


def test_critic_returns_go_for_valid_pre_holdout_workflow(tmp_path: Path) -> None:
    _write_valid_artifacts(tmp_path)

    report = run_validation_critic(tmp_path)

    assert report["verdict"] == "GO"
    assert report["holdout_authorized"] is True
    assert report["next_stage"] == "final_holdout_evaluation"
    assert report["evidence"] == []
    assert (tmp_path / "artifacts" / "critic_report.json").is_file()


def test_critic_returns_fix_first_for_incomplete_model_comparison(tmp_path: Path) -> None:
    _write_valid_artifacts(tmp_path)
    comparison_path = tmp_path / "artifacts" / "model_comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    comparison["models"].pop("random_forest")
    comparison_path.write_text(json.dumps(comparison), encoding="utf-8")

    report = run_validation_critic(tmp_path)

    assert report["verdict"] == "FIX-FIRST"
    assert report["holdout_authorized"] is False
    assert any(check["name"] == "training_only_model_comparison" and check["status"] == "failed" for check in report["checks"])


def test_critic_returns_stop_for_invalid_split(tmp_path: Path) -> None:
    _write_valid_artifacts(tmp_path)
    manifest_path = tmp_path / "artifacts" / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["holdout_row_positions"] = [7, 9]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = run_validation_critic(tmp_path)

    assert report["verdict"] == "STOP"
    assert report["holdout_authorized"] is False
    assert any(check["name"] == "split_integrity" and check["status"] == "failed" for check in report["checks"])
