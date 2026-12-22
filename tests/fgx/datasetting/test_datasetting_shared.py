from __future__ import annotations

import pandas as pd
import pytest

from fgx.datasetting._shared import (
    PAPER_CITATION,
    categorical_columns,
    is_categorical_column,
    read_bundled_csv,
    split_target,
)

# --- read_bundled_csv ---


def test_read_bundled_csv_loads_penguins_file() -> None:
    frame = read_bundled_csv("penguins_dataset.csv")

    assert frame.shape == (342, 6)
    assert frame.columns[0] == "species"


def test_read_bundled_csv_loads_bike_sharing_file() -> None:
    frame = read_bundled_csv("bike_sharing_molnar_dataset.csv")

    assert frame.shape == (728, 18)
    assert "cnt" in frame.columns


def test_read_bundled_csv_rejects_directory_name() -> None:
    with pytest.raises(FileNotFoundError):
        read_bundled_csv("")


def test_read_bundled_csv_raises_for_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match="missing"):
        read_bundled_csv("no_such_dataset.csv")


# --- is_categorical_column / categorical_columns ---


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (pd.Series([1.0, 2.0]), False),
        (pd.Series([1, 2]), False),
        (pd.Series(["a", "b"]), True),
        (pd.Series(["a", "b"], dtype="category"), True),
        (pd.Series([True, False]), True),
        (pd.Series(["a", None], dtype=object), True),
    ],
)
def test_is_categorical_column_by_dtype(values: pd.Series, expected: bool) -> None:
    assert is_categorical_column(values) is expected


def test_categorical_columns_adds_declared_numeric_columns_in_frame_order() -> None:
    frame = pd.DataFrame({"code": [1, 2], "x": [0.5, 1.5], "name": ["a", "b"]})

    assert categorical_columns(frame, declared=["code", "absent"]) == ["code", "name"]


def test_categorical_columns_of_numeric_frame_is_empty() -> None:
    assert categorical_columns(pd.DataFrame({"x": [1.0], "z": [2]})) == []


def test_categorical_columns_of_frame_without_columns_is_empty() -> None:
    assert categorical_columns(pd.DataFrame()) == []


# --- split_target ---


def test_split_target_returns_features_and_target() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})

    features, target = split_target(frame, "y")

    assert list(features.columns) == ["x"]
    assert target.tolist() == [3.0, 4.0]


def test_split_target_keeps_row_order_and_index() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]}, index=[10, 20])

    features, target = split_target(frame, "y")

    assert features.index.tolist() == [10, 20]
    assert target.loc[20] == "b"


def test_split_target_with_empty_rows() -> None:
    frame = pd.DataFrame({"x": pd.Series([], dtype=float), "y": pd.Series([], dtype=float)})

    features, target = split_target(frame, "y")

    assert features.empty and target.empty


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (pd.DataFrame({"x": [1.0]}), "not a column"),
        (pd.DataFrame({"y": [1.0]}), "feature column"),
    ],
)
def test_split_target_rejects_invalid_frames(frame: pd.DataFrame, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        split_target(frame, "y")


def test_paper_citation_names_the_paper() -> None:
    assert "Distribution-Aware Feature Response Explanations" in PAPER_CITATION
