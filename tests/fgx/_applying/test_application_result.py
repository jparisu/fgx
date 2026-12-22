"""Unit tests for ApplicationResult."""

from __future__ import annotations

import base64
import dataclasses
import json
import math

import pytest

from fgx._applying import ApplicationResult


def _result(**changes: object) -> ApplicationResult:
    values: dict[str, object] = {
        "image": b"\x89PNG data",
        "media_type": "image/png",
        "format": "png",
        "problem_type": "classification",
        "target": "species",
        "features": ("island",),
        "class_names": ("Adelie", "Gentoo"),
        "model": "random_forest",
        "metric_name": "accuracy",
        "test_score": 0.9,
        "n_rows": 10,
        "n_train": 7,
        "n_test": 3,
        "credit": "Someone (2020).",
        "warnings": ("A note.",),
        "elapsed_seconds": 1.5,
        "python_code": "import fgx\n",
    }
    values.update(changes)
    return ApplicationResult(**values)  # type: ignore[arg-type]


def test_to_mapping_encodes_the_image_in_base64() -> None:
    mapping = _result().to_mapping()

    assert "image" not in mapping
    assert base64.b64decode(mapping["image_base64"]) == b"\x89PNG data"
    assert mapping["features"] == ["island"]
    assert mapping["class_names"] == ["Adelie", "Gentoo"]


def test_to_mapping_is_json_ready_with_every_field() -> None:
    mapping = json.loads(json.dumps(_result().to_mapping(), allow_nan=False))

    expected = {item.name for item in dataclasses.fields(ApplicationResult)} - {"image"}
    assert set(mapping) == expected | {"image_base64"}
    assert mapping["test_score"] == 0.9


def test_to_mapping_turns_missing_and_nan_scores_into_null_edge_case() -> None:
    assert _result(test_score=None).to_mapping()["test_score"] is None
    assert _result(test_score=math.nan).to_mapping()["test_score"] is None


def test_result_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        _result().model = "knn"  # type: ignore[misc]
