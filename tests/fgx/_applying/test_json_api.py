"""Unit tests for the JSON entry points of the web app."""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest

from fgx._applying.json_api import options_json, profile_csv_json, profile_dataset_json, run_json

FAST: dict[str, Any] = {
    "model_parameters": {"n_estimators": 10},
    "grid_size": 8,
    "explain_rows": 30,
    "dpi": 30,
}

CSV = "size,color,label\n" + "\n".join(
    f"{index / 10:.1f},{'red' if index % 3 else 'blue'},{'big' if index % 2 else 'small'}"
    for index in range(60)
)

RESULT_KEYS = {
    "image_base64",
    "media_type",
    "format",
    "problem_type",
    "target",
    "features",
    "class_names",
    "model",
    "metric_name",
    "test_score",
    "n_rows",
    "n_train",
    "n_test",
    "credit",
    "warnings",
    "elapsed_seconds",
    "python_code",
}


def _envelope(text: str) -> dict[str, Any]:
    value = json.loads(text)
    assert isinstance(value, dict)
    return value


# ---------------------------------------------------------------------------
# options_json
# ---------------------------------------------------------------------------


def test_options_json_answers_the_options() -> None:
    envelope = _envelope(options_json())

    assert envelope["ok"] is True
    assert set(envelope["result"]) == {
        "version",
        "datasets",
        "models",
        "techniques",
        "kernels",
        "defaults",
    }
    assert envelope["result"]["defaults"]["dataset"] == "bike_sharing"


def test_options_json_is_strict_json_edge_case() -> None:
    text = options_json()
    assert "NaN" not in text
    assert _envelope(text)["result"]["kernels"][0] == "gaussian"


# ---------------------------------------------------------------------------
# profile_dataset_json / profile_csv_json
# ---------------------------------------------------------------------------


def test_profile_dataset_json_answers_the_profile() -> None:
    result = _envelope(profile_dataset_json("penguins"))["result"]

    assert (result["name"], result["task"], result["target"]) == (
        "penguins",
        "classification",
        "species",
    )
    assert result["n_rows"] == 342


def test_profile_csv_json_answers_the_profile_of_an_upload() -> None:
    result = _envelope(profile_csv_json(CSV, "shapes.csv"))["result"]

    assert (result["name"], result["task"], result["target"], result["credit"]) == (
        "shapes.csv",
        None,
        None,
        "",
    )
    assert [column["name"] for column in result["columns"]] == ["size", "color", "label"]


@pytest.mark.parametrize(
    ("dataset", "csv_text", "target"),
    [
        ("iris", None, "target"),
        ("breast_cancer", None, "target"),
        (
            None,
            "x,grade\n" + "\n".join(f"{i},{1.0 + i % 2}" for i in range(40)) + "\n40,\n",
            "grade",
        ),
    ],
)
def test_profile_class_labels_are_accepted_as_class_name_by_the_run(
    dataset: str | None, csv_text: str | None, target: str
) -> None:
    if dataset is None:
        profile = _envelope(profile_csv_json(csv_text, "grades.csv"))["result"]  # type: ignore[arg-type]
    else:
        profile = _envelope(profile_dataset_json(dataset))["result"]
    labels = next(column for column in profile["columns"] if column["name"] == target)[
        "class_labels"
    ]
    configuration = {**FAST, "dataset": dataset, "target": target, "techniques": ["PDP"]}

    for label in labels:
        answer = _envelope(run_json(json.dumps({**configuration, "class_name": label}), csv_text))
        assert answer["ok"] is True, answer
        assert f"Class drawn: {label!r}." in answer["result"]["warnings"]
        assert answer["result"]["class_names"] == labels


def test_profile_csv_json_default_file_name_edge_case() -> None:
    assert _envelope(profile_csv_json(CSV))["result"]["name"] == "data.csv"


@pytest.mark.parametrize(
    ("answer", "error_type", "match"),
    [
        (lambda: profile_dataset_json("nope"), "ValueError", "Unknown dataset"),
        (lambda: profile_csv_json("a\n1\n"), "ValueError", "single column"),
        (lambda: profile_csv_json(None), "TypeError", "text or bytes"),  # type: ignore[arg-type]
    ],
)
def test_profile_errors_are_answered_as_data(answer: Any, error_type: str, match: str) -> None:
    envelope = _envelope(answer())

    assert envelope["ok"] is False
    assert envelope["error"]["type"] == error_type
    assert match in envelope["error"]["message"]


# ---------------------------------------------------------------------------
# run_json
# ---------------------------------------------------------------------------


def test_run_json_runs_a_bundled_dataset() -> None:
    configuration = {**FAST, "dataset": "penguins", "features": ["island"]}

    result = _envelope(run_json(json.dumps(configuration)))["result"]

    assert set(result) == RESULT_KEYS
    assert base64.b64decode(result["image_base64"]).startswith(b"\x89PNG")
    assert result["class_names"] == ["Adelie", "Chinstrap", "Gentoo"]
    assert result["features"] == ["island"]
    assert result["metric_name"] == "accuracy"


def test_run_json_runs_an_upload_without_a_dataset_key() -> None:
    configuration = {**FAST, "target": "label", "techniques": ["PDP-class"]}

    result = _envelope(run_json(json.dumps(configuration), CSV))["result"]

    assert result["problem_type"] == "classification"
    assert result["credit"] == ""
    assert "read_table" in result["python_code"]


def test_run_json_with_an_explicit_null_dataset_edge_case() -> None:
    configuration = {**FAST, "dataset": None, "target": "size", "features": ["color"]}

    result = _envelope(run_json(json.dumps(configuration), CSV))["result"]

    assert result["problem_type"] == "regression"
    assert result["features"] == ["color"]


@pytest.mark.parametrize(
    ("configuration", "csv_text", "error_type", "match"),
    [
        ("{nope", None, "JSONDecodeError", "property name"),
        ("[1, 2]", None, "TypeError", "JSON object"),
        ('{"grid_size": 1}', None, "ValueError", "grid_size"),
        ('{"colour": "red"}', None, "ValueError", "Unknown setting"),
        ('{"dataset": "penguins", "target": "label"}', CSV, "ValueError", "not both"),
        ('{"dataset": null}', CSV, "ValueError", "target column"),
        (None, None, "TypeError", "JSON object must be str"),
    ],
)
def test_run_json_answers_errors_as_data(
    configuration: Any, csv_text: str | None, error_type: str, match: str
) -> None:
    envelope = _envelope(run_json(configuration, csv_text))

    assert envelope["ok"] is False
    assert envelope["error"]["type"] == error_type
    assert match in envelope["error"]["message"]
