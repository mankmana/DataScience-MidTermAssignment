"""Create and record the leakage-safe Titanic train/hold-out split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_TARGET_COLUMN = "Survived"
DEFAULT_ID_COLUMN = "PassengerId"
DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42


class SplitError(ValueError):
    """Raised when a valid reproducible split cannot be created."""


def _json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _class_distribution(values: pd.Series) -> dict[str, int]:
    counts = values.value_counts(dropna=False)
    return {str(_json_scalar(value)): int(count) for value, count in counts.items()}


def _read_dataset_card(project_root: Path) -> dict[str, Any]:
    card_path = project_root / "artifacts" / "dataset_card.json"
    if not card_path.is_file():
        raise SplitError(
            f"Dataset card not found at {card_path}. Run the loader before splitting."
        )

    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SplitError(f"Invalid dataset card: {card_path}") from exc

    if not card.get("sha256"):
        raise SplitError("Dataset card must contain a non-empty sha256 value")
    return card


def _row_identifiers(
    dataframe: pd.DataFrame,
    id_column: str | None,
) -> tuple[str, list[Any]]:
    if id_column is not None and id_column in dataframe.columns:
        values = dataframe[id_column]
        if values.isna().any():
            raise SplitError(f"Row identifier column {id_column!r} contains missing values")
        if values.duplicated().any():
            raise SplitError(f"Row identifier column {id_column!r} is not unique")
        return id_column, [_json_scalar(value) for value in values]

    return "__row_position__", list(range(len(dataframe)))


def create_stratified_split(
    dataframe: pd.DataFrame,
    project_root: Path | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    id_column: str | None = DEFAULT_ID_COLUMN,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a reproducible train/hold-out split and write its manifest."""

    if not 0 < test_size < 1:
        raise SplitError("test_size must be greater than 0 and less than 1")
    if dataframe.empty:
        raise SplitError("Cannot split an empty dataframe")
    if target_column not in dataframe.columns:
        raise SplitError(f"Target column {target_column!r} is missing")
    if dataframe[target_column].isna().any():
        raise SplitError("Target column contains missing values")
    if dataframe[target_column].nunique() < 2:
        raise SplitError("Stratification requires at least two target classes")

    root = project_root or Path(__file__).resolve().parents[2]
    card = _read_dataset_card(root)
    if card.get("target_column") != target_column:
        raise SplitError(
            "Dataset card target does not match requested target: "
            f"{card.get('target_column')!r} != {target_column!r}"
        )
    if card.get("rows") != len(dataframe):
        raise SplitError(
            "Dataset card row count does not match dataframe: "
            f"{card.get('rows')} != {len(dataframe)}"
        )

    row_identifier, row_ids = _row_identifiers(dataframe, id_column)
    row_positions = list(range(len(dataframe)))
    train_positions, holdout_positions = train_test_split(
        row_positions,
        test_size=test_size,
        stratify=dataframe[target_column].tolist(),
        random_state=random_state,
    )
    train_positions = sorted(train_positions)
    holdout_positions = sorted(holdout_positions)

    if set(train_positions) & set(holdout_positions):
        raise SplitError("Train and hold-out positions overlap")
    if set(train_positions) | set(holdout_positions) != set(row_positions):
        raise SplitError("Train and hold-out positions do not cover every row")

    train_dataframe = dataframe.iloc[train_positions].copy(deep=True)
    holdout_dataframe = dataframe.iloc[holdout_positions].copy(deep=True)
    manifest = {
        "dataset_card_sha256": card["sha256"],
        "target_column": target_column,
        "row_identifier": row_identifier,
        "test_size": test_size,
        "random_state": random_state,
        "total_rows": len(dataframe),
        "train_rows": len(train_dataframe),
        "holdout_rows": len(holdout_dataframe),
        "train_class_distribution": _class_distribution(
            train_dataframe[target_column]
        ),
        "holdout_class_distribution": _class_distribution(
            holdout_dataframe[target_column]
        ),
        "train_row_positions": train_positions,
        "holdout_row_positions": holdout_positions,
        "train_row_ids": [row_ids[position] for position in train_positions],
        "holdout_row_ids": [row_ids[position] for position in holdout_positions],
    }

    manifest_path = root / "artifacts" / "split_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return train_dataframe, holdout_dataframe, manifest


def main() -> None:
    from ds_system.loader import load_titanic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root or Path(__file__).resolve().parents[2]
    dataframe, _ = load_titanic(root)
    train_dataframe, holdout_dataframe, manifest = create_stratified_split(
        dataframe,
        root,
    )
    print(
        json.dumps(
            {
                "status": "success",
                "train_rows": len(train_dataframe),
                "holdout_rows": len(holdout_dataframe),
                "manifest": "artifacts/split_manifest.json",
                "random_state": manifest["random_state"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
