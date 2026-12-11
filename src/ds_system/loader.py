"""Reproducible raw-data loader for the Kaggle Titanic experiment.

This module intentionally performs no preprocessing. It reads the supplied
Kaggle training CSV, validates the target column, and writes a dataset card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_SOURCE_URL = "https://www.kaggle.com/competitions/titanic/data?select=train.csv"
DEFAULT_RAW_FILENAME = "kaggle_titanic_train.csv"
DEFAULT_TARGET_COLUMN = "Survived"


class DataLoaderError(RuntimeError):
    """Base error for loader failures."""


class DatasetSourceChangedError(DataLoaderError):
    """Raised when the local dataset no longer matches its dataset card."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> str:
    if pd.isna(value):
        return "<NA>"
    return str(value)


def build_dataset_card(
    dataframe: pd.DataFrame,
    *,
    source_url: str,
    source_file: str,
    raw_sha256: str,
    target_column: str,
    retrieved_at: str,
) -> dict[str, Any]:
    """Build metadata without changing the supplied dataframe."""

    if target_column not in dataframe.columns:
        raise DataLoaderError(
            f"Target column {target_column!r} was not found in the raw dataset"
        )

    target_counts = dataframe[target_column].value_counts(dropna=False)
    target_distribution = {
        _json_value(value): int(count) for value, count in target_counts.items()
    }

    return {
        "dataset_name": "Kaggle Titanic training data",
        "source_url": source_url,
        "source_file": source_file,
        "source_version": None,
        "retrieved_at": retrieved_at,
        "retrieval_mode": "user_supplied_local_file",
        "sha256": raw_sha256,
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "column_names": [str(column) for column in dataframe.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()},
        "missing_values": {
            str(column): int(count) for column, count in dataframe.isna().sum().items()
        },
        "target_column": target_column,
        "target_distribution": target_distribution,
        "license_notes": (
            "Kaggle lists this dataset as subject to competition rules. Verify "
            "redistribution permissions before publishing the raw CSV."
        ),
    }


def load_titanic(
    project_root: Path | None = None,
    *,
    source_url: str = DEFAULT_SOURCE_URL,
    raw_filename: str = DEFAULT_RAW_FILENAME,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the local Kaggle Titanic training CSV and write its dataset card.

    The loader does not download, clean, drop, or transform observations. If
    the raw file is missing, the caller must download it from Kaggle and place
    it in ``data/raw/``. If an existing dataset card has a different hash,
    loading stops rather than silently accepting a changed source.
    """

    root = project_root or Path(__file__).resolve().parents[2]
    raw_path = root / "data" / "raw" / raw_filename
    card_path = root / "artifacts" / "dataset_card.json"

    if not raw_path.is_file():
        raise DataLoaderError(
            "Raw Kaggle Titanic training file was not found at "
            f"{raw_path}. Download train.csv from Kaggle and place it there."
        )

    raw_sha256 = _sha256(raw_path)
    existing_card: dict[str, Any] = {}
    if card_path.exists():
        try:
            existing_card = json.loads(card_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DataLoaderError(f"Invalid dataset card: {card_path}") from exc

        recorded_url = existing_card.get("source_url")
        if recorded_url is not None and recorded_url != source_url:
            raise DatasetSourceChangedError(
                f"Dataset source URL changed from {recorded_url!r} to {source_url!r}"
            )

        recorded_hash = existing_card.get("sha256")
        if recorded_hash is not None and recorded_hash != raw_sha256:
            raise DatasetSourceChangedError(
                "Raw dataset hash does not match dataset card: "
                f"expected {recorded_hash}, got {raw_sha256}"
            )

    dataframe = pd.read_csv(raw_path)
    retrieved_at = existing_card.get("retrieved_at") or datetime.now(
        timezone.utc
    ).isoformat()
    card = build_dataset_card(
        dataframe,
        source_url=source_url,
        source_file=f"data/raw/{raw_filename}",
        raw_sha256=raw_sha256,
        target_column=target_column,
        retrieved_at=retrieved_at,
    )

    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(
        json.dumps(card, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return dataframe, card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()

    dataframe, card = load_titanic(args.project_root)
    print(
        json.dumps(
            {
                "status": "success",
                "rows": int(dataframe.shape[0]),
                "columns": int(dataframe.shape[1]),
                "target_column": card["target_column"],
                "sha256": card["sha256"],
                "dataset_card": "artifacts/dataset_card.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
