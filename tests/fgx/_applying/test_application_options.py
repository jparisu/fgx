"""Unit tests for application_options."""

from __future__ import annotations

import json

from fgx import __version__
from fgx._applying import ApplicationConfiguration, application_options
from fgx.datasetting import MODEL_PRESETS, dataset_names


def test_options_list_datasets_models_and_kernels() -> None:
    options = application_options()

    assert options["version"] == __version__
    assert [item["name"] for item in options["datasets"]] == list(dataset_names())
    bike = options["datasets"][0]
    assert set(bike) == {"name", "label", "task", "target", "description", "credit"}
    assert (bike["label"], bike["task"], bike["target"]) == ("Bike sharing", "regression", "cnt")
    assert [item["name"] for item in options["models"]] == list(MODEL_PRESETS)
    assert options["kernels"] == ["gaussian", "epanechnikov", "triangular", "uniform"]


def test_options_techniques_and_defaults() -> None:
    options = application_options()

    regression = options["techniques"]["regression"]
    assert [item["name"] for item in regression if item["default"]] == ["PDP", "m-PDP", "l-PDP"]
    classification = options["techniques"]["classification"]
    assert [item["name"] for item in classification if item["default"]] == [
        "class-dist",
        "PDP-class",
        "l-PDP-class",
    ]
    assert options["defaults"] == ApplicationConfiguration().to_mapping()


def test_options_mark_the_one_class_techniques() -> None:
    techniques = application_options()["techniques"]

    one_class = [item["name"] for item in techniques["classification"] if item["one_class"]]
    assert one_class == ["PDP", "m-PDP", "l-PDP", "l-PDP-std", "all", "raw"]
    assert not any(item["one_class"] for item in techniques["regression"])
    assert all(
        set(item) == {"name", "label", "default", "one_class"} for item in techniques["regression"]
    )


def test_options_are_json_with_lists_for_tuple_parameters_edge_case() -> None:
    options = json.loads(json.dumps(application_options(), allow_nan=False))

    mlp = next(item for item in options["models"] if item["name"] == "mlp")
    assert mlp["parameters"]["regression"]["hidden_layer_sizes"] == [64, 32]
    assert set(mlp["parameters"]) == {"regression", "classification"}
    assert ApplicationConfiguration.from_mapping(options["defaults"]) == ApplicationConfiguration()
