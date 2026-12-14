"""Leakage-safe feature policy and preprocessing for Titanic modeling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_TARGET_COLUMN = "Survived"
NUMERIC_FEATURES = ("Pclass", "Age", "SibSp", "Parch", "Fare")
CATEGORICAL_FEATURES = ("Sex", "Embarked")
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_FEATURES = {
    "PassengerId": "unique row identifier; excluded from modeling",
    "Name": "high-cardinality identifier-like field; excluded from the first model",
    "Ticket": "high-cardinality group identifier; excluded from the first model",
    "Cabin": "77.1% missing in the raw data; excluded from the first model",
}


class FeatureEngineeringError(ValueError):
    """Raised when a leakage-safe feature policy cannot be built."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FeatureEngineeringError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FeatureEngineeringError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise FeatureEngineeringError(f"{description} must be a JSON object")
    return value


def build_feature_policy(
    dataframe: pd.DataFrame,
    project_root: Path,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> dict[str, Any]:
    """Resolve audit findings into an explicit, reproducible feature policy."""

    card = _read_json(project_root / "artifacts" / "dataset_card.json", "dataset card")
    audit = _read_json(project_root / "artifacts" / "audit_report.json", "audit report")
    if audit.get("verdict") == "STOP":
        raise FeatureEngineeringError("Feature engineering is blocked by a STOP audit verdict")
    if card.get("target_column") != target_column:
        raise FeatureEngineeringError("Dataset card target does not match requested target")
    if card.get("rows") != len(dataframe):
        raise FeatureEngineeringError("Dataset card row count does not match dataframe")
    if card.get("sha256") != audit.get("dataset_card_sha256"):
        raise FeatureEngineeringError("Audit report does not reference the current dataset")
    missing = [column for column in MODEL_FEATURES if column not in dataframe.columns]
    if missing:
        raise FeatureEngineeringError(f"Required model features are missing: {missing}")

    policy = {
        "stage": "feature_engineering",
        "status": "success",
        "dataset_card_sha256": card["sha256"],
        "audit_verdict_before_resolution": audit.get("verdict"),
        "target_column": target_column,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "excluded_features": [
            {"column": column, "decision": "exclude", "reason": reason}
            for column, reason in EXCLUDED_FEATURES.items()
            if column in dataframe.columns
        ],
        "transformations": {
            "numeric": [
                "median imputation with missing indicators",
                "standard scaling",
            ],
            "categorical": [
                "most-frequent imputation",
                "one-hot encoding with unknown-category handling",
            ],
        },
        "fit_scope": "inside each training fold through the model pipeline",
        "holdout_policy": "holdout rows are not used for fitting, feature decisions, or model selection",
    }
    policy_path = project_root / "artifacts" / "feature_policy.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(
        json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return policy


def _one_hot_encoder() -> OneHotEncoder:
    """Create a dense, unknown-safe encoder across supported sklearn versions."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    """Build transformations without fitting them to any data."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Place an estimator behind the unfitted leakage-safe preprocessor."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )
