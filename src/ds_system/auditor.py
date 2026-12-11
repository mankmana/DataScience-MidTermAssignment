"""Audit raw tabular data before exploratory analysis or model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ds_system.contracts import Verdict


DEFAULT_TARGET_COLUMN = "Survived"
DEFAULT_ID_COLUMN = "PassengerId"


class AuditError(RuntimeError):
    """Raised when the audit cannot establish a trustworthy result."""


def _json_scalar(value: Any) -> Any:
    """Convert common pandas/numpy scalar values to JSON-safe values."""

    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _normalise_name(name: Any) -> str:
    return str(name).strip().lower().replace(" ", "_")


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise AuditError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise AuditError(f"{description} must contain a JSON object: {path}")
    return value


def _missingness(dataframe: pd.DataFrame) -> dict[str, dict[str, Any]]:
    rows = len(dataframe)
    return {
        str(column): {
            "count": int(count),
            "rate": float(count / rows) if rows else 0.0,
        }
        for column, count in dataframe.isna().sum().items()
    }


def _duplicate_summary(dataframe: pd.DataFrame) -> dict[str, Any]:
    duplicate_mask = dataframe.duplicated(keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = (
        int(dataframe.loc[duplicate_mask].drop_duplicates().shape[0])
        if duplicate_rows
        else 0
    )
    return {
        "duplicate_row_count": duplicate_rows,
        "duplicate_group_count": duplicate_groups,
        "has_duplicates": duplicate_rows > 0,
    }


def _identifier_columns(
    dataframe: pd.DataFrame,
    *,
    id_column: str | None,
) -> list[dict[str, Any]]:
    rows = len(dataframe)
    findings: list[dict[str, Any]] = []
    for column in dataframe.columns:
        values = dataframe[column]
        unique_count = int(values.nunique(dropna=False))
        unique_rate = float(unique_count / rows) if rows else 0.0
        normalised = _normalise_name(column)
        exact_identifier_name = (
            column == id_column
            or normalised in {"id", "passenger_id", "passengerid"}
            or normalised.endswith("_id")
        )
        high_cardinality = unique_count >= 10 and unique_rate >= 0.90
        if exact_identifier_name or high_cardinality:
            reasons = []
            if exact_identifier_name:
                reasons.append("column name indicates an identifier")
            if high_cardinality:
                reasons.append("at least 90% of values are distinct")
            findings.append(
                {
                    "column": str(column),
                    "unique_count": unique_count,
                    "unique_rate": unique_rate,
                    "reason": "; ".join(reasons),
                    "decision": (
                        "exclude_from_modeling"
                        if exact_identifier_name
                        else "review_before_modeling"
                    ),
                }
            )
    return findings


def _target_duplicate_columns(
    dataframe: pd.DataFrame,
    target_column: str,
) -> list[str]:
    target = dataframe[target_column]
    return [
        str(column)
        for column in dataframe.columns
        if column != target_column and dataframe[column].equals(target)
    ]


def _post_outcome_columns(
    dataframe: pd.DataFrame,
    target_column: str,
) -> list[dict[str, str]]:
    post_outcome_names = {
        "alive",
        "survived",
        "survival",
        "outcome",
        "result",
        "death",
        "deceased",
    }
    findings = []
    for column in dataframe.columns:
        normalised = _normalise_name(column)
        if column != target_column and normalised in post_outcome_names:
            findings.append(
                {
                    "column": str(column),
                    "decision": "exclude_from_modeling",
                    "reason": "field directly represents or is recorded after the target outcome",
                }
            )
    return findings


def _redundant_or_derived_columns(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    present = {_normalise_name(column): str(column) for column in dataframe.columns}
    pairs = (
        (("pclass", "class"), "Pclass and class may be duplicate class representations"),
        (("embarked", "embark_town"), "Embarked and embark_town may duplicate embarkation information"),
        (("cabin", "deck"), "Cabin and deck may duplicate cabin information"),
        (("sex", "who"), "who may be derived from Sex and age"),
        (("sex", "adult_male"), "adult_male may be derived from Sex and age"),
    )
    findings: list[dict[str, Any]] = []
    for pair, reason in pairs:
        if all(name in present for name in pair):
            findings.append(
                {
                    "columns": [present[name] for name in pair],
                    "decision": "review_before_modeling",
                    "reason": reason,
                }
            )
    return findings


def _split_integrity(
    dataframe: pd.DataFrame,
    project_root: Path,
    *,
    dataset_card: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    manifest = _read_json(
        project_root / "artifacts" / "split_manifest.json", "split manifest"
    )
    problems: list[str] = []
    train_positions = manifest.get("train_row_positions")
    holdout_positions = manifest.get("holdout_row_positions")
    if not isinstance(train_positions, list) or not isinstance(holdout_positions, list):
        problems.append("split manifest does not contain row positions")
        return {"valid": False, "problems": problems}, problems

    positions = train_positions + holdout_positions
    invalid_positions = any(
        not isinstance(position, int) or not 0 <= position < len(dataframe)
        for position in positions
    )
    if invalid_positions:
        problems.append("split manifest contains an invalid row position")
        return {
            "valid": False,
            "row_identifier": manifest.get("row_identifier"),
            "train_rows": len(train_positions),
            "holdout_rows": len(holdout_positions),
            "problems": problems,
        }, problems
    if len(set(train_positions)) != len(train_positions):
        problems.append("train row positions contain duplicates")
    if len(set(holdout_positions)) != len(holdout_positions):
        problems.append("holdout row positions contain duplicates")

    all_positions = set(range(len(dataframe)))
    train_set = set(train_positions)
    holdout_set = set(holdout_positions)
    if train_set & holdout_set:
        problems.append("train and holdout row positions overlap")
    if train_set | holdout_set != all_positions:
        problems.append("train and holdout row positions do not cover every row")
    if manifest.get("total_rows") != len(dataframe):
        problems.append("split manifest row count does not match dataframe")
    if manifest.get("dataset_card_sha256") != dataset_card.get("sha256"):
        problems.append("split manifest does not reference the current dataset card")

    row_identifier = manifest.get("row_identifier")
    if row_identifier and row_identifier != "__row_position__":
        if row_identifier not in dataframe.columns:
            problems.append(f"split row identifier {row_identifier!r} is missing")
        else:
            values = dataframe[row_identifier]
            if values.isna().any() or values.duplicated().any():
                problems.append("split row identifier is missing or non-unique")
            else:
                expected_train_ids = {
                    _json_scalar(values.iloc[position]) for position in train_positions
                }
                expected_holdout_ids = {
                    _json_scalar(values.iloc[position]) for position in holdout_positions
                }
                if set(manifest.get("train_row_ids", [])) != expected_train_ids:
                    problems.append("train row IDs do not match train positions")
                if set(manifest.get("holdout_row_ids", [])) != expected_holdout_ids:
                    problems.append("holdout row IDs do not match holdout positions")

    return {
        "valid": not problems,
        "row_identifier": row_identifier,
        "train_rows": len(train_positions),
        "holdout_rows": len(holdout_positions),
        "position_overlap": bool(train_set & holdout_set),
        "positions_cover_dataset": train_set | holdout_set == all_positions,
        "problems": problems,
    }, problems


def build_audit_report(
    dataframe: pd.DataFrame,
    *,
    project_root: Path,
    target_column: str = DEFAULT_TARGET_COLUMN,
    id_column: str | None = DEFAULT_ID_COLUMN,
) -> dict[str, Any]:
    """Build and persist a leakage-focused audit report without mutating data."""

    if dataframe.empty:
        raise AuditError("Cannot audit an empty dataframe")
    dataset_card = _read_json(
        project_root / "artifacts" / "dataset_card.json", "dataset card"
    )
    if target_column not in dataframe.columns:
        raise AuditError(f"Target column {target_column!r} is missing")
    if dataset_card.get("target_column") != target_column:
        raise AuditError("Dataset card target does not match the requested target")
    if dataset_card.get("rows") != len(dataframe):
        raise AuditError("Dataset card row count does not match dataframe")
    if dataset_card.get("column_names") != [str(column) for column in dataframe.columns]:
        raise AuditError("Dataset card columns do not match dataframe")

    missingness = _missingness(dataframe)
    missing_feature_columns = [
        column
        for column, details in missingness.items()
        if details["count"] > 0 and column != target_column
    ]
    duplicates = _duplicate_summary(dataframe)
    constants = [
        str(column)
        for column in dataframe.columns
        if dataframe[column].nunique(dropna=False) <= 1
    ]
    identifiers = _identifier_columns(dataframe, id_column=id_column)
    target_duplicates = _target_duplicate_columns(dataframe, target_column)
    post_outcome = _post_outcome_columns(dataframe, target_column)
    redundant = _redundant_or_derived_columns(dataframe)
    split_report, split_problems = _split_integrity(
        dataframe, project_root, dataset_card=dataset_card
    )

    decisions: list[dict[str, Any]] = []
    for finding in identifiers:
        decisions.append({"category": "identifier", **finding})
    for column in target_duplicates:
        decisions.append(
            {
                "category": "target_duplicate",
                "column": column,
                "decision": "exclude_from_modeling",
                "reason": "column exactly duplicates the target",
            }
        )
    decisions.extend({"category": "post_outcome", **finding} for finding in post_outcome)
    decisions.extend({"category": "redundant_or_derived", **finding} for finding in redundant)
    decisions.extend(
        {
            "category": "missing_values",
            "column": column,
            "decision": "define_training_only_imputation_policy",
            "reason": "feature contains missing values and requires a fitted pipeline policy",
        }
        for column in missing_feature_columns
    )
    decisions.extend(
        {
            "category": "constant_column",
            "column": column,
            "decision": "exclude_from_modeling",
            "reason": "column has no observed variation",
        }
        for column in constants
    )

    stop_reasons = list(split_problems)
    if dataframe[target_column].isna().any():
        stop_reasons.append("target contains missing values")
    if target_column not in dataframe.columns:
        stop_reasons.append("target column is missing")

    fix_first_reasons = []
    if duplicates["has_duplicates"]:
        fix_first_reasons.append("duplicate rows require an explicit handling decision")
    if identifiers or target_duplicates or post_outcome or redundant:
        fix_first_reasons.append("suspicious features require explicit modeling decisions")
    if missing_feature_columns:
        fix_first_reasons.append("missing features require a training-only imputation policy")
    if constants:
        fix_first_reasons.append("constant columns require an explicit handling decision")

    verdict: Verdict
    if stop_reasons:
        verdict = "STOP"
    elif fix_first_reasons:
        verdict = "FIX-FIRST"
    else:
        verdict = "GO"

    titanic_fields = {
        field: next(
            (str(column) for column in dataframe.columns if _normalise_name(column) == field),
            None,
        )
        for field in (
            "alive",
            "survived",
            "class",
            "who",
            "adult_male",
            "deck",
            "embark_town",
            "embarked",
        )
    }
    report = {
        "stage": "data_audit",
        "status": "success",
        "verdict": verdict,
        "dataset_card_sha256": dataset_card.get("sha256"),
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "target_column": target_column,
        "missingness": missingness,
        "duplicate_summary": duplicates,
        "constant_columns": constants,
        "identifier_like_columns": identifiers,
        "target_duplicate_columns": target_duplicates,
        "post_outcome_columns": post_outcome,
        "redundant_or_derived_columns": redundant,
        "titanic_field_presence": titanic_fields,
        "split_integrity": split_report,
        "decisions": decisions,
        "fix_first_reasons": fix_first_reasons,
        "stop_reasons": stop_reasons,
    }
    report_path = project_root / "artifacts" / "audit_report.json"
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
    report = build_audit_report(dataframe, project_root=root)
    print(
        json.dumps(
            {
                "status": report["status"],
                "verdict": report["verdict"],
                "audit_report": "artifacts/audit_report.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
