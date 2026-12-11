import json
from pathlib import Path

import pandas as pd
import pytest

from ds_system.splitter import SplitError, create_stratified_split


def _dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": range(1, 11),
            "Survived": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "Age": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
        }
    )


def _write_dataset_card(project_root: Path, rows: int = 10) -> None:
    card_path = project_root / "artifacts" / "dataset_card.json"
    card_path.parent.mkdir(parents=True)
    card_path.write_text(
        json.dumps(
            {
                "dataset_name": "test",
                "target_column": "Survived",
                "rows": rows,
                "sha256": "test-dataset-hash",
            }
        ),
        encoding="utf-8",
    )


def test_split_is_stratified_disjoint_and_complete(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_dataset_card(tmp_path)

    train, holdout, manifest = create_stratified_split(dataframe, tmp_path)

    assert len(train) == 8
    assert len(holdout) == 2
    assert set(train["PassengerId"]).isdisjoint(set(holdout["PassengerId"]))
    assert set(train["PassengerId"]) | set(holdout["PassengerId"]) == set(
        dataframe["PassengerId"]
    )
    assert train["Survived"].value_counts().to_dict() == {0: 4, 1: 4}
    assert holdout["Survived"].value_counts().to_dict() == {0: 1, 1: 1}
    assert manifest["dataset_card_sha256"] == "test-dataset-hash"
    assert manifest["train_rows"] == 8
    assert manifest["holdout_rows"] == 2

    saved_manifest = json.loads(
        (tmp_path / "artifacts" / "split_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved_manifest == manifest


def test_split_is_reproducible(tmp_path: Path) -> None:
    dataframe = _dataframe()
    _write_dataset_card(tmp_path)

    first_train, first_holdout, first_manifest = create_stratified_split(
        dataframe, tmp_path
    )
    second_train, second_holdout, second_manifest = create_stratified_split(
        dataframe, tmp_path
    )

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_holdout, second_holdout)
    assert first_manifest == second_manifest


def test_split_does_not_modify_input_dataframe(tmp_path: Path) -> None:
    dataframe = _dataframe()
    before = dataframe.copy(deep=True)
    _write_dataset_card(tmp_path)

    create_stratified_split(dataframe, tmp_path)

    pd.testing.assert_frame_equal(dataframe, before)


def test_split_requires_dataset_card(tmp_path: Path) -> None:
    with pytest.raises(SplitError, match="Dataset card not found"):
        create_stratified_split(_dataframe(), tmp_path)


def test_split_rejects_card_with_wrong_row_count(tmp_path: Path) -> None:
    _write_dataset_card(tmp_path, rows=9)

    with pytest.raises(SplitError, match="row count"):
        create_stratified_split(_dataframe(), tmp_path)
