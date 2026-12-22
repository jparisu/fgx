"""Unit tests for profile_table and profile_dataset."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fgx._applying import ApplicationConfiguration, profile_dataset, profile_table, run_application
from fgx.datasetting import dataset_metadata


def _columns(profile: dict[str, object]) -> dict[str, dict[str, object]]:
    return {column["name"]: column for column in profile["columns"]}  # type: ignore[attr-defined,index]


def test_profile_table_describes_every_column_of_an_upload() -> None:
    table = pd.DataFrame(
        {
            "size": [1.5, 2.0, 3.25, np.nan, 2.0, 7.0, 8.0],
            "color": ["red", "blue", "red", "red", None, "blue", "red"],
            "flag": [1, 0, 1, 1, 0, 0, 1],
        }
    )

    profile = profile_table(table, "shapes.csv")

    assert profile["name"] == "shapes.csv"
    assert (profile["task"], profile["target"], profile["credit"]) == (None, None, "")
    assert (profile["n_rows"], profile["n_columns"]) == (7, 3)
    columns = _columns(profile)
    assert columns["size"] == {
        "name": "size",
        "kind": "numerical",
        "n_unique": 5,
        "n_missing": 1,
        "examples": ["1.5", "2.0", "3.25", "7.0", "8.0"],
        "suggested_type": "numerical",
        "period": None,
        "class_labels": ["1.5", "2.0", "3.25", "7.0", "8.0"],
        "task": "regression",
    }
    assert columns["color"]["kind"] == "categorical"
    assert columns["color"]["examples"] == ["red", "blue"]
    assert columns["flag"]["suggested_type"] == "categorical"  # a 0/1 flag
    json.dumps(profile)


def test_profile_dataset_uses_the_metadata() -> None:
    profile = profile_dataset("bike_sharing")
    metadata = dataset_metadata("bike_sharing")

    assert (profile["task"], profile["target"]) == ("regression", "cnt")
    assert profile["credit"] == metadata.credit()
    columns = _columns(profile)
    assert columns["mnth"]["suggested_type"] == "cyclic"
    assert columns["mnth"]["period"] == 12.0
    assert columns["season"]["suggested_type"] == "categorical"
    assert columns["yr"]["suggested_type"] == "numerical"  # not declared categorical
    assert "cnt" in columns


def test_profile_class_labels_are_the_classes_a_run_names() -> None:
    table = pd.DataFrame(
        {
            "x": np.arange(8.0),
            "grade": [2.0, 1.0, np.nan, 2.0, 1.0, 3.0, 3.0, 1.0],
            "color": ["red", "blue", "red", None, "green", "blue", "red", "red"],
        }
    )

    columns = _columns(profile_table(table))

    assert columns["grade"]["class_labels"] == ["1", "2", "3"]  # whole-number floats
    assert columns["grade"]["examples"] == ["2.0", "1.0", "3.0"]
    assert columns["color"]["class_labels"] == ["blue", "green", "red"]
    result = run_application(
        ApplicationConfiguration(
            dataset=None,
            target="grade",
            features=["x"],
            test_size=0.0,
            explain_split="all",
            grid_size=4,
            dpi=30,
            model_parameters={"n_estimators": 5},
        ),
        table.drop(columns=["color"]),
    )
    assert list(result.class_names) == columns["grade"]["class_labels"]


@pytest.mark.parametrize("name", ["iris", "breast_cancer", "penguins"])
def test_profile_dataset_class_labels_are_the_dataset_class_names(name: str) -> None:
    profile = profile_dataset(name)
    target = _columns(profile)[profile["target"]]  # type: ignore[index]

    result = run_application(
        ApplicationConfiguration(
            dataset=name, grid_size=4, explain_rows=20, dpi=30, model_parameters={"n_estimators": 5}
        )
    )

    assert target["class_labels"] == list(result.class_names)
    assert target["class_labels"] != target["examples"] or name == "penguins"


def test_profile_class_labels_of_a_column_that_cannot_be_a_class_edge_case() -> None:
    table = pd.DataFrame({"many": np.arange(60.0), "empty": [np.nan] * 60})

    columns = _columns(profile_table(table))

    assert columns["many"]["class_labels"] is None  # more than 50 distinct values
    assert columns["empty"]["class_labels"] is None
    assert _columns(profile_dataset("bike_sharing"))["cnt"]["class_labels"] is None


def test_profile_dataset_of_a_generated_dataset_is_repeatable() -> None:
    assert profile_dataset("synthetic_regression") == profile_dataset("synthetic_regression")


def test_profile_table_keeps_five_examples_and_an_all_missing_column_edge_case() -> None:
    table = pd.DataFrame({"x": np.arange(20.0), "empty": [np.nan] * 20})

    columns = _columns(profile_table(table))

    assert columns["x"]["examples"] == ["0.0", "1.0", "2.0", "3.0", "4.0"]
    assert columns["empty"]["n_unique"] == 0
    assert columns["empty"]["examples"] == []
    assert columns["empty"]["n_missing"] == 20


def test_profile_table_and_dataset_reject_bad_inputs() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        profile_table([[1, 2]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown dataset"):
        profile_dataset("nope")


def test_profile_task_of_a_column_reads_every_value_not_only_the_examples() -> None:
    table = pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 2.5], "x": range(8)})

    columns = _columns(profile_table(table, "scores.csv"))

    assert columns["score"]["examples"] == ["1.0", "2.0", "3.0", "4.0", "5.0"]
    assert columns["score"]["task"] == "regression"  # 2.5 is not among the examples


def test_profile_task_of_text_and_few_integers_is_classification() -> None:
    table = pd.DataFrame({"color": ["red", "blue"] * 4, "flag": [0, 1] * 4})

    columns = _columns(profile_table(table, "flags.csv"))

    assert (columns["color"]["task"], columns["flag"]["task"]) == ("classification",) * 2
