"""Reproducible, training-only exploratory analysis for the Titanic data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_TARGET_COLUMN = "Survived"


class EDAError(ValueError):
    """Raised when exploratory analysis cannot honor the data contracts."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise EDAError(f"{description} not found at {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EDAError(f"Invalid {description}: {path}") from exc
    if not isinstance(value, dict):
        raise EDAError(f"{description} must be a JSON object")
    return value


def _json_value(value: Any) -> Any:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if hasattr(value, "item"):
        return _json_value(value.item())
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _training_subset(
    dataframe: pd.DataFrame,
    project_root: Path,
    *,
    target_column: str,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    card = _read_json(project_root / "artifacts" / "dataset_card.json", "dataset card")
    manifest = _read_json(
        project_root / "artifacts" / "split_manifest.json", "split manifest"
    )
    audit = _read_json(project_root / "artifacts" / "audit_report.json", "audit report")

    if target_column not in dataframe.columns:
        raise EDAError(f"Target column {target_column!r} is missing")
    if card.get("target_column") != target_column:
        raise EDAError("Dataset card target does not match requested target")
    if card.get("rows") != len(dataframe):
        raise EDAError("Dataset card row count does not match dataframe")
    if manifest.get("dataset_card_sha256") != card.get("sha256"):
        raise EDAError("Split manifest does not reference the current dataset")
    if audit.get("verdict") == "STOP":
        raise EDAError("EDA is blocked by a STOP audit verdict")
    if not audit.get("split_integrity", {}).get("valid"):
        raise EDAError("EDA is blocked by invalid split integrity")

    positions = manifest.get("train_row_positions")
    if not isinstance(positions, list) or not positions:
        raise EDAError("Split manifest does not contain training positions")
    if any(not isinstance(position, int) or not 0 <= position < len(dataframe) for position in positions):
        raise EDAError("Split manifest contains invalid training positions")

    return dataframe.iloc[positions].copy(deep=True), manifest, card, audit


def _summary(value: pd.Series) -> dict[str, Any]:
    description = value.describe()
    return {
        str(key): _json_value(item)
        for key, item in description.items()
        if key in {"count", "mean", "std", "min", "25%", "50%", "75%", "max"}
    }


def _class_balance(target: pd.Series) -> dict[str, Any]:
    counts = target.value_counts(dropna=False).sort_index()
    total = len(target)
    return {
        str(label): {
            "count": int(count),
            "rate": float(count / total) if total else 0.0,
        }
        for label, count in counts.items()
    }


def _group_differences(dataframe: pd.DataFrame, target_column: str) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for column in dataframe.columns:
        if column == target_column:
            continue
        values = dataframe[column]
        unique_count = values.nunique(dropna=False)
        is_small_numeric = pd.api.types.is_numeric_dtype(values) and unique_count <= 10
        is_categorical = (
            pd.api.types.is_object_dtype(values)
            or pd.api.types.is_string_dtype(values)
            or isinstance(values.dtype, pd.CategoricalDtype)
        )
        if not (is_small_numeric or is_categorical) or unique_count > 12:
            continue
        grouped = dataframe.assign(_group=values.astype(object).where(values.notna(), "<NA>")).groupby(
            "_group", dropna=False
        )[target_column]
        groups[str(column)] = {
            str(label): {
                "count": int(series.count()),
                "target_rate": float(series.mean()),
            }
            for label, series in grouped
        }
    return groups


def _write_class_balance_plot(target: pd.Series, path: Path) -> None:
    counts = target.value_counts(dropna=False).sort_index()
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar([str(label) for label in counts.index], counts.values, color="#4472C4")
    axis.set(title="Training-set target balance", xlabel="Survived", ylabel="Rows")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_missingness_plot(dataframe: pd.DataFrame, path: Path) -> None:
    missing = dataframe.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    figure, axis = plt.subplots(figsize=(8, 4))
    if missing.empty:
        axis.text(0.5, 0.5, "No missing values", ha="center", va="center")
        axis.set_axis_off()
    else:
        axis.bar(missing.index.astype(str), missing.values, color="#ED7D31")
        axis.set(title="Missing values in the training set", ylabel="Missing rows")
        axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_numeric_plot(dataframe: pd.DataFrame, target_column: str, path: Path) -> None:
    numeric_columns = [
        str(column)
        for column in dataframe.select_dtypes(include="number").columns
        if column != target_column
    ][:6]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes_flat = axes.ravel()
    for axis, column in zip(axes_flat, numeric_columns):
        values_by_class = [
            dataframe.loc[dataframe[target_column] == label, column].dropna()
            for label in sorted(dataframe[target_column].dropna().unique())
        ]
        labels = [str(label) for label in sorted(dataframe[target_column].dropna().unique())]
        axis.boxplot(values_by_class)
        axis.set_xticks(range(1, len(labels) + 1), labels=labels)
        axis.set(title=column, xlabel=target_column, ylabel="Value")
    for axis in axes_flat[len(numeric_columns):]:
        axis.set_axis_off()
    figure.suptitle("Numeric feature distributions by target (training set)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_group_plot(dataframe: pd.DataFrame, target_column: str, path: Path) -> None:
    group_columns = list(_group_differences(dataframe, target_column))[:4]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes_flat = axes.ravel()
    for axis, column in zip(axes_flat, group_columns):
        rates = dataframe.assign(_group=dataframe[column].astype(object).where(dataframe[column].notna(), "<NA>")).groupby(
            "_group", dropna=False
        )[target_column].mean()
        axis.bar([str(label) for label in rates.index], rates.values, color="#70AD47")
        axis.set(title=f"Survival rate by {column}", ylabel="Mean Survived")
        axis.tick_params(axis="x", rotation=45)
    for axis in axes_flat[len(group_columns):]:
        axis.set_axis_off()
    figure.suptitle("Training-set group differences")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_eda_report(
    dataframe: pd.DataFrame,
    project_root: Path | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> dict[str, Any]:
    """Create descriptive EDA artifacts using only rows assigned to training."""

    root = project_root or Path(__file__).resolve().parents[2]
    training, manifest, card, audit = _training_subset(
        dataframe, root, target_column=target_column
    )
    numeric_columns = [
        str(column)
        for column in training.select_dtypes(include="number").columns
        if column != target_column
    ]
    categorical_columns = [
        str(column)
        for column in training.columns
        if column != target_column and (
            pd.api.types.is_object_dtype(training[column])
            or pd.api.types.is_string_dtype(training[column])
            or isinstance(training[column].dtype, pd.CategoricalDtype)
        )
    ]
    missingness = {
        str(column): {
            "count": int(count),
            "rate": float(count / len(training)) if len(training) else 0.0,
        }
        for column, count in training.isna().sum().items()
    }
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = root / "artifacts"

    plot_paths = {
        "class_balance": figures_dir / "eda_class_balance.png",
        "missingness": figures_dir / "eda_missingness.png",
        "numeric_target_relationships": figures_dir / "eda_numeric_target_relationships.png",
        "group_target_rates": figures_dir / "eda_group_target_rates.png",
    }
    _write_class_balance_plot(training[target_column], plot_paths["class_balance"])
    _write_missingness_plot(training, plot_paths["missingness"])
    _write_numeric_plot(training, target_column, plot_paths["numeric_target_relationships"])
    _write_group_plot(training, target_column, plot_paths["group_target_rates"])

    report = {
        "stage": "eda",
        "status": "success",
        "dataset_card_sha256": card.get("sha256"),
        "audit_verdict": audit.get("verdict"),
        "target_column": target_column,
        "analysis_scope": {
            "training_only": True,
            "training_rows": int(len(training)),
            "holdout_rows": int(len(manifest.get("holdout_row_positions", []))),
            "holdout_used": False,
            "purpose": "descriptive exploration; no model-selection decisions",
        },
        "class_balance": _class_balance(training[target_column]),
        "missingness": missingness,
        "numeric_columns": numeric_columns,
        "numeric_summary": {column: _summary(training[column]) for column in numeric_columns},
        "categorical_columns": categorical_columns,
        "group_target_rates": _group_differences(training, target_column),
        "plots": {
            name: str(path.relative_to(root)) for name, path in plot_paths.items()
        },
    }
    artifact_path = artifacts_dir / "eda_report.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    markdown = [
        "# Exploratory Data Analysis",
        "",
        "This report is descriptive. All calculations and plots use training rows only; the hold-out rows were not used.",
        "",
        f"- Dataset hash: `{report['dataset_card_sha256']}`",
        f"- Training rows: `{report['analysis_scope']['training_rows']}`",
        f"- Hold-out rows excluded: `{report['analysis_scope']['holdout_rows']}`",
        f"- Target: `{target_column}`",
        "",
        "## Target balance",
        "",
    ]
    markdown.extend(
        f"- `{label}`: {details['count']} rows ({details['rate']:.1%})"
        for label, details in report["class_balance"].items()
    )
    markdown.extend(["", "## Missingness", ""])
    markdown.extend(
        f"- `{column}`: {details['count']} missing ({details['rate']:.1%})"
        for column, details in report["missingness"].items()
        if details["count"]
    )
    if not any(details["count"] for details in report["missingness"].values()):
        markdown.append("- No missing values were observed in the training rows.")
    markdown.extend(
        [
            "",
            "## Group differences",
            "",
            "The following target rates are descriptive observations, not feature-selection decisions:",
            "",
        ]
    )
    for column, groups in report["group_target_rates"].items():
        values = ", ".join(
            f"{label}={details['target_rate']:.1%} (n={details['count']})"
            for label, details in groups.items()
        )
        markdown.append(f"- `{column}`: {values}")
    markdown.extend(["", "## Figures", ""])
    markdown.extend(f"- [{name}](./figures/{Path(path).name})" for name, path in report["plots"].items())
    markdown.extend(["", "## Modeling boundary", "", "EDA does not fit transformations, tune models, or inspect hold-out outcomes.", ""])
    (reports_dir / "eda_report.md").write_text("\n".join(markdown), encoding="utf-8")
    return report


def main() -> None:
    from ds_system.loader import load_titanic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_root or Path(__file__).resolve().parents[2]
    dataframe, _ = load_titanic(root)
    report = build_eda_report(dataframe, root)
    print(
        json.dumps(
            {
                "status": report["status"],
                "training_rows": report["analysis_scope"]["training_rows"],
                "holdout_used": report["analysis_scope"]["holdout_used"],
                "eda_report": "reports/eda_report.md",
                "eda_artifact": "artifacts/eda_report.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
