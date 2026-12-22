"""Unit tests for the package-private helpers of fgx._applying."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from fgx._applying import _shared
from fgx.datasetting import DatasetMetadata, PenguinsDatasetAsset, SyntheticRegressionDatasetAsset
from fgx.explaining.layering import LayerRegistry
from fgx.mathing.localiting.kerneling import UniformKernel
from fgx.mathing.randoming import RandomGenerator

TablePlanFactory = Callable[..., _shared.TablePlan]
RunPlanFactory = Callable[..., _shared.RunPlan]


# ---------------------------------------------------------------------------
# techniques, labels
# ---------------------------------------------------------------------------


def test_techniques_per_task_draw_registered_layers_and_have_the_task_defaults() -> None:
    for problem_type in _shared.PROBLEM_TYPES:
        for name in _shared.technique_names(problem_type):
            for entry in _shared.TECHNIQUE_ROWS[name]:
                layer_name = entry[0] if isinstance(entry, tuple) else entry
                assert LayerRegistry.contains(layer_name)
    assert _shared.default_techniques("regression") == ("PDP", "m-PDP", "l-PDP")
    assert _shared.default_techniques("classification") == (
        "class-dist",
        "PDP-class",
        "l-PDP-class",
    )
    assert "class-violin" not in _shared.technique_names("regression")


def test_check_techniques_accepts_the_task_techniques_edge_case() -> None:
    _shared.check_techniques([], "regression")
    _shared.check_techniques(("raw", "PDP"), "classification")
    with pytest.raises(ValueError, match="are not regression techniques"):
        _shared.check_techniques(("PDP", "PDP-class"), "regression")


def test_labels_fall_back_to_the_capitalized_name() -> None:
    assert _shared.model_label("mlp") == "Neural network (MLP)"
    assert _shared.model_label("new_model") == "New model"
    assert _shared.dataset_label("penguins") == "Palmer penguins"
    assert _shared.dataset_label("breast_cancer") == "Breast cancer"


# ---------------------------------------------------------------------------
# bundled datasets
# ---------------------------------------------------------------------------


def test_load_bundled_draws_generated_datasets_from_the_generator() -> None:
    first = _shared.load_bundled("synthetic_regression", RandomGenerator(3))
    again = _shared.load_bundled("synthetic_regression", RandomGenerator(3))

    assert isinstance(first, SyntheticRegressionDatasetAsset)
    pd.testing.assert_frame_equal(first.full_dataframe(), again.full_dataframe())
    assert isinstance(_shared.load_bundled("penguins", RandomGenerator(3)), PenguinsDatasetAsset)
    assert _shared.bundled_takes_rng("synthetic_regression")
    assert not _shared.bundled_takes_rng("penguins")


def test_load_bundled_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        _shared.load_bundled("nope", RandomGenerator(0))
    with pytest.raises(ValueError, match="Unknown dataset"):
        _shared.bundled_takes_rng("nope")


# ---------------------------------------------------------------------------
# column rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["a", "b"], True),
        ([True, False], True),
        (pd.Categorical(["x", "y"]), True),
        ([1.5, 2.0], False),
        ([1, 2], False),
    ],
)
def test_is_text_column(values: object, expected: bool) -> None:
    assert _shared.is_text_column(pd.Series(values)) is expected


def test_holds_integers_ignores_missing_values_edge_case() -> None:
    assert _shared.holds_integers(pd.Series([1.0, np.nan, 3.0]))
    assert not _shared.holds_integers(pd.Series([1.0, 2.5]))
    assert _shared.holds_integers(pd.Series([], dtype=float))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["a", "b", "a"], "classification"),
        ([0, 1, 2, 1], "classification"),
        ([0.0, 1.0, np.nan], "classification"),
        (list(range(11)), "regression"),
        ([0.5, 1.0], "regression"),
    ],
)
def test_guess_problem_type(values: list[object], expected: str) -> None:
    assert _shared.guess_problem_type(pd.Series(values)) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["b", "a", None, "b"], ["a", "b"]),
        ([2, 0, 1, 1], ["0", "1", "2"]),
        ([2.0, 1.0, np.nan], ["1", "2"]),
        ([0.5, 1.5, 0.5], ["0.5", "1.5"]),
        ([True, False], ["False", "True"]),
    ],
)
def test_class_labels_are_sorted_text(values: list[object], expected: list[str]) -> None:
    assert _shared.class_labels(pd.Series(values)) == expected


def test_class_labels_of_a_column_that_cannot_be_a_target_edge_case() -> None:
    assert _shared.class_labels(pd.Series([np.nan, np.nan])) is None
    assert _shared.class_labels(pd.Series(range(_shared.MAX_CLASSES + 1))) is None
    assert _shared.class_labels(pd.Series(range(_shared.MAX_CLASSES))) is not None


def test_class_labels_rejects_a_list_error() -> None:
    with pytest.raises(AttributeError):
        _shared.class_labels([1, 2])  # type: ignore[arg-type]


def test_one_class_techniques_are_classification_techniques() -> None:
    offered = set(_shared.technique_names("classification"))
    assert offered >= _shared.ONE_CLASS_TECHNIQUES
    assert not {"class-dist", "PDP-class", "l-PDP-class"} & _shared.ONE_CLASS_TECHNIQUES


def test_infer_column_types_of_an_upload_and_of_a_dataset() -> None:
    frame = pd.DataFrame(
        {
            "flag": [0, 1, 1],
            "count": [0, 1, 2],
            "text": ["a", "b", "a"],
            "month": [1, 2, 3],
        }
    )
    metadata = DatasetMetadata(
        name="demo",
        description="",
        task="regression",
        target="y",
        categorical_features=("count", "missing"),
        cyclic_features={"month": 12, "text": 2, "absent": 7},
    )

    assert _shared.infer_column_types(frame, None) == (["flag", "text"], {})
    assert _shared.infer_column_types(frame, metadata) == (["count", "text"], {"month": 12.0})


def test_infer_column_types_of_an_empty_column_edge_case() -> None:
    frame = pd.DataFrame({"empty": [np.nan, np.nan], "x": [1.0, 2.5]})
    assert _shared.infer_column_types(frame, None) == ([], {})


def test_json_value_converts_containers_numpy_and_nan() -> None:
    value = _shared.json_value(
        {"a": (1, np.int64(2)), "b": MappingProxyType({"c": np.float64(0.5)}), "d": float("nan")}
    )
    assert value == {"a": [1, 2], "b": {"c": 0.5}, "d": None}
    json.dumps(value, allow_nan=False)


# ---------------------------------------------------------------------------
# run plan and options
# ---------------------------------------------------------------------------


def test_run_plan_properties(run_plan: RunPlanFactory) -> None:
    plan = run_plan()

    assert plan.backend == "matplotlib"
    assert run_plan(format="html").backend == "plotly"
    assert plan.explained_categorical == ("season",)
    assert plan.explained_cyclic == {"mnth": 12.0}
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.seed = 1  # type: ignore[misc]


def test_builder_and_pipeline_options(table_plan: TablePlanFactory) -> None:
    options = _shared.builder_options(table_plan(), True, {"n_estimators": 5})
    assert options == {"categorical_features": ["yr"], "scale_numeric": True, "n_estimators": 5}
    assert _shared.builder_options(table_plan(numeric_categorical=()), None, {}) == {}
    assert _shared.pipeline_options(0.25, "drop") == {"test_size": 0.25, "missing": "drop"}


def test_plot_options_leave_out_the_plot_defaults(run_plan: RunPlanFactory) -> None:
    assert _shared.plot_options(run_plan(features=("temp",))) == {
        "techniques": [["ICE", "PDP"], ["l-ICE", "l-PDP"]],
        "grid_size": 50,
    }
    options = _shared.plot_options(
        run_plan(kernel="uniform", bandwidth_factor=2.0, class_name="a", distribution=False)
    )
    assert options["categorical_features"] == ["season"]
    assert options["categorical_smoothing"] == 0.1
    assert options["cyclic_features"] == {"mnth": 12.0}
    assert (options["kernel"], options["bandwidth_factor"]) == (UniformKernel, 2.0)
    assert (options["class_selector"], options["distribution"]) == ("a", False)


CLASSIFICATION_TECHNIQUES = ("class-dist", "PDP-class", "l-PDP-class")


def test_plot_options_draw_class_shares_when_features_mix_kinds(run_plan: RunPlanFactory) -> None:
    options = _shared.plot_options(run_plan(techniques=CLASSIFICATION_TECHNIQUES))
    assert options["techniques"] == [
        [("class-dist", {"categorical_counts": False})],
        ["PDP-class"],
        ["l-PDP-class"],
    ]


def test_plot_options_keep_class_counts_with_one_feature_kind(run_plan: RunPlanFactory) -> None:
    for features in (("season",), ("temp", "mnth")):
        options = _shared.plot_options(
            run_plan(features=features, techniques=CLASSIFICATION_TECHNIQUES)
        )
        assert options["techniques"] == [[name] for name in CLASSIFICATION_TECHNIQUES]


def test_plot_options_leave_other_techniques_unchanged_edge_case(
    run_plan: RunPlanFactory,
) -> None:
    options = _shared.plot_options(run_plan(techniques=("PDP-class", "class-violin")))
    assert options["techniques"] == [["PDP-class"], ["class-violin"]]


def test_plot_options_draw_each_mean_over_its_ice_curves(run_plan: RunPlanFactory) -> None:
    options = _shared.plot_options(run_plan(techniques=("PDP", "l-PDP-std", "all")))
    assert options["techniques"] == [
        ["ICE", "PDP"],
        ["l-PDP-std", "l-PDP"],
        [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"],
    ]


def test_plot_options_reject_a_plan_that_is_not_a_run_plan_error() -> None:
    with pytest.raises(AttributeError):
        _shared.plot_options(object())  # type: ignore[arg-type]


def test_export_options_depend_on_the_backend_edge_case(run_plan: RunPlanFactory) -> None:
    assert _shared.export_options(run_plan(dpi=60)) == {"dpi": 60}
    assert _shared.export_options(run_plan(format="html")) == {"backend": "plotly"}
