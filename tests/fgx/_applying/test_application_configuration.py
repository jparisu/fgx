"""Unit tests for ApplicationConfiguration."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fgx._applying import ApplicationConfiguration

# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_defaults_match_the_web_app_defaults() -> None:
    configuration = ApplicationConfiguration()

    assert configuration.dataset == "bike_sharing"
    assert configuration.target is None
    assert configuration.task == "auto"
    assert configuration.features == ()
    assert configuration.categorical_features is None
    assert configuration.cyclic_features is None
    assert (configuration.max_rows, configuration.test_size) == (2000, 0.3)
    assert (configuration.explain_split, configuration.explain_rows) == ("test", 300)
    assert (configuration.model, configuration.grid_size, configuration.kernel) == (
        "random_forest",
        50,
        "gaussian",
    )
    assert (configuration.bandwidth_factor, configuration.categorical_smoothing) == (1.0, 0.1)
    assert (configuration.format, configuration.dpi, configuration.seed) == ("png", 110, 0)


def test_construction_normalizes_containers_and_numbers() -> None:
    configuration = ApplicationConfiguration(
        features=["temp", "hum"],  # type: ignore[arg-type]
        cyclic_features={"mnth": 12},
        model_parameters={"n_estimators": 10},
        techniques=["pdp", "l_pdp"],  # type: ignore[arg-type]
        grid_size=20.0,  # type: ignore[arg-type]
        width=8,
    )

    assert configuration.features == ("temp", "hum")
    assert dict(configuration.cyclic_features or {}) == {"mnth": 12.0}
    assert configuration.techniques == ("PDP", "l-PDP")
    assert configuration.grid_size == 20 and isinstance(configuration.grid_size, int)
    assert configuration.width == 8.0
    with pytest.raises(TypeError):
        configuration.model_parameters["n_estimators"] = 5  # type: ignore[index]


@pytest.mark.parametrize(
    ("settings", "value"),
    [
        ({"max_rows": 10}, 10),
        ({"max_rows": None}, None),
        ({"test_size": 0.0, "explain_split": "train"}, 0.0),
        ({"seed": 2**32 - 1}, 2**32 - 1),
        ({"grid_size": 500}, 500),
        ({"categorical_smoothing": 1.0}, 1.0),
    ],
)
def test_construction_accepts_the_bounds_edge_case(settings: dict[str, Any], value: object) -> None:
    configuration = ApplicationConfiguration(**settings)
    name = next(iter(settings))
    assert getattr(configuration, name) == value


@pytest.mark.parametrize(
    ("settings", "error", "match"),
    [
        ({"max_rows": 9}, ValueError, "max_rows must be at least 10"),
        ({"test_size": 1.0}, ValueError, "test_size"),
        ({"explain_rows": 0}, ValueError, "explain_rows"),
        ({"grid_size": 1}, ValueError, "grid_size must be between 2 and 500"),
        ({"grid_size": 2.5}, TypeError, "whole number"),
        ({"bandwidth_factor": 0}, ValueError, "greater than 0"),
        ({"categorical_smoothing": 1.5}, ValueError, "categorical_smoothing"),
        ({"dpi": 20}, ValueError, "dpi"),
        ({"width": 0}, ValueError, "width"),
        ({"height": 51}, ValueError, "height"),
        ({"seed": -1}, ValueError, "seed"),
        ({"seed": 2**32}, ValueError, "seed"),
        ({"distribution": 1}, TypeError, "distribution"),
        ({"task": "ranking"}, ValueError, "task"),
        ({"kernel": "cosine"}, ValueError, "kernel"),
        ({"format": "gif"}, ValueError, "format"),
        ({"model": "svm"}, ValueError, "model"),
        ({"dataset": "nope"}, ValueError, "Unknown dataset"),
        ({"target": ""}, ValueError, "target"),
        ({"features": "temp"}, TypeError, "features"),
        ({"features": ["a", "a"]}, ValueError, "more than once"),
        ({"cyclic_features": {"mnth": 0}}, ValueError, "cyclic_features"),
        ({"model_parameters": []}, TypeError, "model_parameters"),
        ({"techniques": []}, ValueError, "at least one technique"),
        ({"techniques": ["ICE"]}, ValueError, "Unknown technique"),
        ({"seed": True}, TypeError, "seed"),
    ],
)
def test_construction_rejects_invalid_values(
    settings: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ApplicationConfiguration(**settings)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"test_size": 0.0}, "no test rows"),
        ({"features": ["temp"], "drop_columns": ["temp"]}, "explained and dropped"),
        ({"categorical_features": ["mnth"], "cyclic_features": {"mnth": 12}}, "categorical and"),
        ({"target": "cnt", "features": ["cnt"]}, "cannot be explained"),
        ({"task": "regression", "class_name": "a"}, "class_name"),
        ({"task": "regression", "techniques": ["class-dist"]}, "regression techniques"),
    ],
)
def test_construction_rejects_contradicting_settings(settings: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ApplicationConfiguration(**settings)


# ---------------------------------------------------------------------------
# from_mapping / to_mapping
# ---------------------------------------------------------------------------


def test_from_mapping_reads_json_settings() -> None:
    mapping = json.loads(
        '{"dataset": "penguins", "features": ["island"], "model": "mlp",'
        ' "model_parameters": {"hidden_layer_sizes": [8, 4]}, "explain_rows": null}'
    )

    configuration = ApplicationConfiguration.from_mapping(mapping)

    assert configuration.dataset == "penguins"
    assert configuration.features == ("island",)
    assert configuration.model_parameters["hidden_layer_sizes"] == [8, 4]
    assert configuration.explain_rows is None
    assert configuration.grid_size == 50


def test_to_mapping_round_trips_through_json() -> None:
    configuration = ApplicationConfiguration(
        features=("temp",), cyclic_features={"mnth": 12.0}, techniques=("PDP",), class_name=None
    )

    mapping = json.loads(json.dumps(configuration.to_mapping()))

    assert ApplicationConfiguration.from_mapping(mapping) == configuration
    assert mapping["features"] == ["temp"]
    assert mapping["cyclic_features"] == {"mnth": 12.0}


def test_to_mapping_keys_are_the_settings_edge_case() -> None:
    mapping = ApplicationConfiguration().to_mapping()

    assert list(mapping) == [
        "dataset",
        "target",
        "task",
        "features",
        "categorical_features",
        "cyclic_features",
        "drop_columns",
        "missing",
        "max_rows",
        "test_size",
        "explain_split",
        "explain_rows",
        "model",
        "model_parameters",
        "scale_numeric",
        "techniques",
        "grid_size",
        "kernel",
        "bandwidth_factor",
        "categorical_smoothing",
        "class_name",
        "distribution",
        "format",
        "dpi",
        "width",
        "height",
        "seed",
    ]
    json.dumps(mapping)


def test_from_mapping_empty_mapping_gives_the_defaults_edge_case() -> None:
    assert ApplicationConfiguration.from_mapping({}) == ApplicationConfiguration()


def test_from_mapping_rejects_unknown_keys_and_non_mappings() -> None:
    with pytest.raises(ValueError, match="Unknown setting"):
        ApplicationConfiguration.from_mapping({"colour": "red"})
    with pytest.raises(TypeError, match="mapping"):
        ApplicationConfiguration.from_mapping([("seed", 1)])  # type: ignore[arg-type]
