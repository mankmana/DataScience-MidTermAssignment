"""Independent validation gate for the leakage-safe data-science workflow."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from ds_system.feature_engineering import MODEL_FEATURES
from ds_system.modeler import METRIC_NAMES, build_model_pipelines


VERDICTS = ("GO", "FIX-FIRST", "STOP")
REQUIRED_ARTIFACTS = {
    "dataset_card": "dataset card",
    "split_manifest": "split manifest",
    "audit_report": "audit report",
    "eda_report": "EDA report",
    "feature_policy": "feature policy",
    "model_comparison": "model comparison",
}


class CriticError(ValueError):
    """Raised when the validation critic cannot write a review."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise CriticError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CriticError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise CriticError(f"{description} must be a JSON object")
    return value


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _add_check(
    checks: list[dict[str, Any]],
    *,
    name: str,
    passed: bool,
    severity: str,
    evidence: str,
    corrective_action: str,
) -> None:
    checks.append(
        {
            "name": name,
            "status": "passed" if passed else "failed",
            "severity_if_failed": severity,
            "evidence": evidence,
            "corrective_action": corrective_action,
        }
    )


def _check_split(
    checks: list[dict[str, Any]], card: dict[str, Any], manifest: dict[str, Any]
) -> None:
    train = manifest.get("train_row_positions")
    holdout = manifest.get("holdout_row_positions")
    valid_lists = isinstance(train, list) and isinstance(holdout, list)
    valid_positions = valid_lists and all(
        isinstance(position, int) and not isinstance(position, bool)
        for position in [*train, *holdout]
    )
    expected_rows = card.get("rows")
    position_sets_valid = False
    if valid_positions and isinstance(expected_rows, int):
        train_set = set(train)
        holdout_set = set(holdout)
        position_sets_valid = (
            not train_set.intersection(holdout_set)
            and len(train_set) == len(train)
            and len(holdout_set) == len(holdout)
            and train_set.union(holdout_set) == set(range(expected_rows))
            and manifest.get("total_rows") == expected_rows
        )
    _add_check(
        checks,
        name="split_integrity",
        passed=bool(position_sets_valid),
        severity="STOP",
        evidence=(
            f"train={len(train) if isinstance(train, list) else 'missing'}, "
            f"holdout={len(holdout) if isinstance(holdout, list) else 'missing'}, "
            f"total={expected_rows!r}; positions are disjoint and complete={position_sets_valid}"
        ),
        corrective_action="Recreate the stratified split and manifest before continuing.",
    )


def _check_hashes(
    checks: list[dict[str, Any]], artifacts: dict[str, dict[str, Any]]
) -> None:
    card_hash = artifacts["dataset_card"].get("sha256")
    mismatches = {
        name: artifact.get("dataset_card_sha256")
        for name, artifact in artifacts.items()
        if name != "dataset_card" and "dataset_card_sha256" in artifact
        and artifact.get("dataset_card_sha256") != card_hash
    }
    _add_check(
        checks,
        name="dataset_provenance_consistency",
        passed=bool(card_hash) and not mismatches,
        severity="STOP",
        evidence=f"dataset hash={card_hash!r}; mismatches={mismatches or 'none'}",
        corrective_action="Regenerate downstream artifacts from the same dataset card.",
    )


def _check_feature_policy(
    checks: list[dict[str, Any]], policy: dict[str, Any], target_column: str
) -> None:
    numeric = policy.get("numeric_features")
    categorical = policy.get("categorical_features")
    model_features = [*(numeric if isinstance(numeric, list) else []), *(categorical if isinstance(categorical, list) else [])]
    passed = (
        policy.get("status") == "success"
        and policy.get("target_column") == target_column
        and model_features
        and target_column not in model_features
        and set(model_features) == set(MODEL_FEATURES)
        and "training fold" in str(policy.get("fit_scope", ""))
        and "not used" in str(policy.get("holdout_policy", ""))
        and isinstance(policy.get("excluded_features"), list)
    )
    _add_check(
        checks,
        name="feature_policy",
        passed=bool(passed),
        severity="FIX-FIRST",
        evidence=(
            f"features={model_features}; fit_scope={policy.get('fit_scope')!r}; "
            f"holdout_policy={policy.get('holdout_policy')!r}"
        ),
        corrective_action="Document all feature exclusions and move every transformation into the training-fold pipeline.",
    )


def _check_pipeline_definition(checks: list[dict[str, Any]]) -> None:
    try:
        pipelines = build_model_pipelines()
        pipeline_names = list(pipelines)
        valid = bool(pipelines) and all(
            isinstance(pipeline, Pipeline)
            and isinstance(pipeline.named_steps.get("preprocessor"), ColumnTransformer)
            for pipeline in pipelines.values()
        )
    except Exception as exc:  # pragma: no cover - defensive gate for third-party APIs
        pipeline_names = []
        valid = False
        evidence = f"pipeline construction raised {type(exc).__name__}: {exc}"
    else:
        evidence = f"pipelines={pipeline_names}; every preprocessor is a ColumnTransformer={valid}"
    _add_check(
        checks,
        name="pipeline_definition",
        passed=valid,
        severity="STOP",
        evidence=evidence,
        corrective_action="Restore the unfitted Pipeline/ColumnTransformer definition before model review.",
    )


def _check_eda_scope(checks: list[dict[str, Any]], eda: dict[str, Any]) -> None:
    scope = eda.get("analysis_scope", {})
    passed = (
        eda.get("status") == "success"
        and scope.get("training_only") is True
        and scope.get("holdout_used") is False
    )
    _add_check(
        checks,
        name="eda_scope",
        passed=passed,
        severity="STOP",
        evidence=f"training_only={scope.get('training_only')!r}; holdout_used={scope.get('holdout_used')!r}",
        corrective_action="Regenerate EDA using training rows only and record the scope explicitly.",
    )


def _check_model_comparison(
    checks: list[dict[str, Any]], comparison: dict[str, Any], manifest: dict[str, Any], target_column: str
) -> None:
    models = comparison.get("models")
    model_names = set(models) if isinstance(models, dict) else set()
    required_models = {"dummy_prior", "logistic_regression", "random_forest"}
    cv = comparison.get("cv", {})
    primary = comparison.get("primary_metric")
    selected = comparison.get("selected_model")
    metrics_valid = True
    if isinstance(models, dict):
        for model_report in models.values():
            model_metrics = model_report.get("metrics", {}) if isinstance(model_report, dict) else {}
            if set(METRIC_NAMES) - set(model_metrics):
                metrics_valid = False
                continue
            for metric in METRIC_NAMES:
                values = model_metrics[metric]
                if not isinstance(values, dict) or not _finite_number(values.get("mean")) or not _finite_number(values.get("std")):
                    metrics_valid = False
    training_rows_match = comparison.get("training_rows") == len(manifest.get("train_row_positions", []))
    holdout_rows_match = comparison.get("holdout_rows") == len(manifest.get("holdout_row_positions", []))
    selected_supported = False
    if isinstance(models, dict) and selected in models and primary in METRIC_NAMES:
        selected_mean = models[selected].get("metrics", {}).get(primary, {}).get("mean")
        baseline_mean = models.get("dummy_prior", {}).get("metrics", {}).get(primary, {}).get("mean")
        selected_supported = _finite_number(selected_mean) and _finite_number(baseline_mean) and selected != "dummy_prior" and selected_mean > baseline_mean
    passed = (
        comparison.get("status") == "success"
        and comparison.get("target_column") == target_column
        and model_names.issuperset(required_models)
        and len(model_names - {"dummy_prior"}) >= 2
        and cv.get("procedure") == "StratifiedKFold"
        and isinstance(cv.get("n_splits"), int)
        and cv.get("n_splits") >= 2
        and cv.get("shuffle") is True
        and isinstance(cv.get("random_state"), int)
        and cv.get("training_only") is True
        and primary in METRIC_NAMES
        and metrics_valid
        and selected_supported
        and comparison.get("holdout_evaluation") == "not_run"
        and training_rows_match
        and holdout_rows_match
    )
    _add_check(
        checks,
        name="training_only_model_comparison",
        passed=bool(passed),
        severity="FIX-FIRST",
        evidence=(
            f"models={sorted(model_names)}; cv={cv}; primary_metric={primary!r}; "
            f"selected={selected!r}; selected_beats_dummy={selected_supported}; "
            f"holdout_evaluation={comparison.get('holdout_evaluation')!r}"
        ),
        corrective_action="Re-run model comparison with the required baseline, metrics, stratified CV, and untouched hold-out.",
    )


def run_validation_critic(project_root: Path | None = None) -> dict[str, Any]:
    """Review workflow artifacts and persist exactly one validation verdict."""

    root = project_root or Path(__file__).resolve().parents[2]
    checks: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}
    for key, description in REQUIRED_ARTIFACTS.items():
        try:
            artifacts[key] = _read_json(root / "artifacts" / f"{key}.json", description)
        except CriticError as exc:
            _add_check(
                checks,
                name=f"artifact:{key}",
                passed=False,
                severity="STOP" if key in {"dataset_card", "split_manifest", "audit_report"} else "FIX-FIRST",
                evidence=str(exc),
                corrective_action=f"Run the {description} stage and create its artifact.",
            )

    if all(key in artifacts for key in ("dataset_card", "split_manifest")):
        _check_split(checks, artifacts["dataset_card"], artifacts["split_manifest"])
        _check_hashes(checks, artifacts)
    if "feature_policy" in artifacts and "dataset_card" in artifacts:
        _check_feature_policy(
            checks,
            artifacts["feature_policy"],
            str(artifacts["dataset_card"].get("target_column", "Survived")),
        )
    if "eda_report" in artifacts:
        _check_eda_scope(checks, artifacts["eda_report"])
    if all(key in artifacts for key in ("model_comparison", "split_manifest", "dataset_card")):
        _check_model_comparison(
            checks,
            artifacts["model_comparison"],
            artifacts["split_manifest"],
            str(artifacts["dataset_card"].get("target_column", "Survived")),
        )
    _check_pipeline_definition(checks)

    failed = [check for check in checks if check["status"] == "failed"]
    if any(check["severity_if_failed"] == "STOP" for check in failed):
        verdict = "STOP"
    elif failed:
        verdict = "FIX-FIRST"
    else:
        verdict = "GO"
    evidence = [check["evidence"] for check in failed]
    corrective_actions = [check["corrective_action"] for check in failed]
    report = {
        "stage": "validation_critic",
        "status": "success",
        "verdict": verdict,
        "scope": "pre_holdout_gate",
        "checks": checks,
        "evidence": evidence,
        "corrective_actions": corrective_actions,
        "holdout_authorized": verdict == "GO",
        "next_stage": "final_holdout_evaluation" if verdict == "GO" else None,
    }
    report_path = root / "artifacts" / "critic_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    report = run_validation_critic(args.project_root)
    print(
        json.dumps(
            {
                "status": report["status"],
                "verdict": report["verdict"],
                "holdout_authorized": report["holdout_authorized"],
                "critic_report": "artifacts/critic_report.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
