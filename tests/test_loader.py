import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from ds_system import loader


RAW_CSV = b"PassengerId,Survived,Age,Sex\n1,1,22,female\n2,0,35,male\n3,1,,female\n"


def _write_raw_file(project_root: Path, contents: bytes = RAW_CSV) -> Path:
    raw_path = project_root / "data" / "raw" / "kaggle_titanic_train.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(contents)
    return raw_path


def test_load_titanic_creates_dataset_card_without_preprocessing(
    tmp_path: Path,
) -> None:
    raw_path = _write_raw_file(tmp_path)

    dataframe, card = loader.load_titanic(tmp_path)

    card_path = tmp_path / "artifacts" / "dataset_card.json"
    expected_hash = hashlib.sha256(RAW_CSV).hexdigest()

    assert raw_path.read_bytes() == RAW_CSV
    assert card_path.is_file()
    assert dataframe.shape == (3, 4)
    assert list(dataframe.columns) == ["PassengerId", "Survived", "Age", "Sex"]
    assert card["rows"] == len(dataframe)
    assert card["columns"] == len(dataframe.columns)
    assert card["sha256"] == expected_hash
    assert card["target_column"] == "Survived"
    assert card["target_distribution"] == {"1": 2, "0": 1}
    assert card["missing_values"]["Age"] == 1

    saved_card = json.loads(card_path.read_text(encoding="utf-8"))
    assert saved_card == card


def test_existing_dataset_card_reuses_the_same_hash(tmp_path: Path) -> None:
    _write_raw_file(tmp_path)
    first_dataframe, first_card = loader.load_titanic(tmp_path)
    second_dataframe, second_card = loader.load_titanic(tmp_path)

    pd.testing.assert_frame_equal(first_dataframe, second_dataframe)
    assert first_card == second_card


def test_changed_raw_file_is_rejected(tmp_path: Path) -> None:
    _write_raw_file(tmp_path)
    loader.load_titanic(tmp_path)
    _write_raw_file(tmp_path, b"PassengerId,Survived\n1,0\n")

    with pytest.raises(loader.DatasetSourceChangedError):
        loader.load_titanic(tmp_path)


def test_missing_raw_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(loader.DataLoaderError, match="not found"):
        loader.load_titanic(tmp_path)


def test_build_dataset_card_does_not_change_dataframe() -> None:
    dataframe = pd.DataFrame({"Survived": [1, 0], "Age": [22, 35]})
    before = dataframe.copy(deep=True)

    loader.build_dataset_card(
        dataframe,
        source_url="https://example.test/titanic.csv",
        source_file="data/raw/kaggle_titanic_train.csv",
        raw_sha256="abc123",
        target_column="Survived",
        retrieved_at="2026-01-01T00:00:00+00:00",
    )

    pd.testing.assert_frame_equal(dataframe, before)
