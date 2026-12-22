from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.PredictionHyperPlane import PredictionHyperPlane
from fgx.mathing.dataholding import Grid, HyperPlane


def _classification_explanation() -> FGXplanation:
    grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1, 2])})
    predictions_values = np.empty(grid.shape(), dtype=object)
    weight_values = np.empty(grid.shape(), dtype=float)

    for feature_index in range(2):
        for dataset_index in range(3):
            predictions_values[feature_index, dataset_index] = {
                "negative": float(feature_index + dataset_index),
                "positive": float(feature_index + dataset_index + 10),
            }
            weight_values[feature_index, dataset_index] = 1.0 / (dataset_index + 1)

    predictions = HyperPlane(grid, predictions_values)
    weights = HyperPlane(grid, weight_values)
    return FGXplanation(predictions=predictions, weights=weights)


def test_predictions_and_weights_must_share_the_same_grid() -> None:
    shared_grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1])})
    other_grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1])})
    predictions = HyperPlane(shared_grid, np.empty(shared_grid.shape(), dtype=object))
    weights = HyperPlane(other_grid, np.ones(other_grid.shape()))

    with pytest.raises(ValueError):
        FGXplanation(predictions=predictions, weights=weights)


def test_predictions_and_weights_share_the_same_grid() -> None:
    explanation = _classification_explanation()

    assert explanation.predictions.grid() is explanation.weights.grid()


def test_for_point_drops_the_last_dimension() -> None:
    explanation = _classification_explanation()

    point_explanation = explanation.for_point(1)

    assert point_explanation.predictions.shape() == (2,)
    assert point_explanation.weights.shape() == (2,)


def test_for_class_returns_predictions_for_the_requested_label() -> None:
    explanation = _classification_explanation()

    class_explanation = explanation.for_class("positive")

    assert class_explanation.predictions.shape() == explanation.predictions.shape()
    assert class_explanation.predictions[1, 2] == 13.0
    assert class_explanation.weights.grid() is class_explanation.predictions.grid()


# ---------------------------------------------------------------------------
# for_point
# ---------------------------------------------------------------------------


def test_for_point_keeps_the_instance_ice_curve_and_weights() -> None:
    explanation = _classification_explanation()

    point = explanation.for_point(2)

    assert point.predictions[1] == {"negative": 3.0, "positive": 13.0}
    assert point.weights[1] == pytest.approx(1.0 / 3.0)


def test_for_point_accepts_negative_positions_edge_case() -> None:
    explanation = _classification_explanation()

    assert explanation.for_point(-1).predictions[0] == explanation.for_point(2).predictions[0]


def test_for_point_rejects_out_of_bounds_positions() -> None:
    with pytest.raises(IndexError):
        _classification_explanation().for_point(3)


def test_for_point_rejects_grids_without_a_study_axis() -> None:
    grid = Grid({"dataset_index": np.array([0, 1])})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))

    with pytest.raises(ValueError, match="study-feature axis"):
        explanation.for_point(0)


# ---------------------------------------------------------------------------
# for_class
# ---------------------------------------------------------------------------


def test_for_class_returns_a_float_array_for_numeric_predictions() -> None:
    explanation = _classification_explanation()

    values = explanation.for_class("negative").predictions._values

    assert values.dtype == float
    np.testing.assert_array_equal(values, [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])


def test_for_class_accepts_a_class_position() -> None:
    explanation = _classification_explanation()

    np.testing.assert_array_equal(
        explanation.for_class(1).predictions._values,
        explanation.for_class("positive").predictions._values,
    )


def test_for_class_keeps_non_numeric_predictions_as_objects_edge_case() -> None:
    grid = Grid({"feature": np.array([0.0]), "dataset_index": np.array([0, 1])})
    values = np.empty(grid.shape(), dtype=object)
    values[0, 0] = {"label": "a"}
    values[0, 1] = {"label": "b"}
    explanation = FGXplanation(HyperPlane(grid, values), HyperPlane(grid, np.ones(grid.shape())))

    selected = explanation.for_class("label").predictions._values

    assert selected.dtype == object
    assert selected.tolist() == [["a", "b"]]


def test_for_class_on_already_selected_values_accepts_target_only() -> None:
    selected = _classification_explanation().for_class("negative")

    assert selected.for_class("target").predictions is not None
    with pytest.raises(KeyError):
        selected.for_class("positive")


def test_for_class_rejects_unknown_class_names() -> None:
    with pytest.raises(KeyError):
        _classification_explanation().for_class("missing")


# ---------------------------------------------------------------------------
# normalization_factor
# ---------------------------------------------------------------------------


def test_normalization_factor_sums_weights_over_instances() -> None:
    factor = _classification_explanation().normalization_factor()

    assert factor.grid().keys() == ("feature",)
    np.testing.assert_allclose(factor._values, [1.0 + 0.5 + 1.0 / 3.0] * 2)


def test_normalization_factor_keeps_multi_feature_axes() -> None:
    grid = Grid({"a": np.arange(2), "b": np.arange(3), "dataset_index": np.arange(4)})
    weights = np.arange(24, dtype=float).reshape(2, 3, 4)
    explanation = FGXplanation(HyperPlane(grid, np.zeros(grid.shape())), HyperPlane(grid, weights))

    factor = explanation.normalization_factor()

    assert factor.shape() == (2, 3)
    np.testing.assert_allclose(factor._values, weights.sum(axis=-1))


def test_normalization_factor_is_zero_without_weights_edge_case() -> None:
    grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1])})
    explanation = FGXplanation(
        HyperPlane(grid, np.ones((2, 2))), HyperPlane(grid, np.zeros((2, 2)))
    )

    np.testing.assert_array_equal(explanation.normalization_factor()._values, [0.0, 0.0])


def test_normalization_factor_rejects_grids_without_a_study_axis() -> None:
    grid = Grid({"dataset_index": np.array([0, 1])})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))

    with pytest.raises(ValueError, match="study-feature axis"):
        explanation.normalization_factor()


# ---------------------------------------------------------------------------
# for_grid_point
# ---------------------------------------------------------------------------


def test_for_grid_point_keeps_every_instance_of_one_feature_value() -> None:
    explanation = _classification_explanation()

    grid_point = explanation.for_grid_point(1)

    assert grid_point.predictions.grid().keys() == ("dataset_index",)
    assert grid_point.predictions.shape() == (3,)
    assert grid_point.predictions[2] == {"negative": 3.0, "positive": 13.0}
    np.testing.assert_allclose(grid_point.weights._values, [1.0, 0.5, 1.0 / 3.0])
    assert grid_point.weights.grid() is grid_point.predictions.grid()


def test_for_grid_point_takes_one_position_per_study_feature() -> None:
    grid = Grid({"a": np.arange(2), "b": np.arange(3), "dataset_index": np.arange(4)})
    predictions = np.arange(24, dtype=float).reshape(2, 3, 4)
    weights = predictions / 24.0
    explanation = FGXplanation(HyperPlane(grid, predictions), HyperPlane(grid, weights))

    grid_point = explanation.for_grid_point((1, 2))

    np.testing.assert_array_equal(grid_point.predictions._values, predictions[1, 2])
    np.testing.assert_array_equal(grid_point.weights._values, weights[1, 2])


def test_for_grid_point_accepts_negative_positions_edge_case() -> None:
    explanation = _classification_explanation()

    last = explanation.for_grid_point(-1)

    assert last.predictions[0] == explanation.for_grid_point(1).predictions[0]
    assert explanation.for_grid_point((0,)).predictions[0] == {"negative": 0.0, "positive": 10.0}


def test_for_grid_point_rejects_out_of_bounds_positions() -> None:
    with pytest.raises(IndexError):
        _classification_explanation().for_grid_point(2)


def test_for_grid_point_rejects_a_wrong_number_of_positions() -> None:
    with pytest.raises(ValueError, match="one position per study-feature axis"):
        _classification_explanation().for_grid_point((0, 1))


def test_for_grid_point_rejects_non_integer_positions() -> None:
    with pytest.raises(TypeError):
        _classification_explanation().for_grid_point(0.5)  # type: ignore[arg-type]


def test_for_grid_point_rejects_grids_without_a_study_axis() -> None:
    grid = Grid({"dataset_index": np.array([0, 1])})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))

    with pytest.raises(ValueError, match="study-feature axis"):
        explanation.for_grid_point(0)


# ---------------------------------------------------------------------------
# predictions stored as one array per class (PredictionHyperPlane)
# ---------------------------------------------------------------------------


def _bimodal_context() -> ExplanationContext:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-3.0, 0.3, 100), rng.normal(3.0, 0.3, 100)])
    data = pd.DataFrame({"x": x, "z": rng.normal(size=200)})
    base = RegressionBaseConfiguration(lambda X: X["x"].to_numpy() + X["z"].to_numpy(), data)
    feature = NumericalFeatureConfiguration.from_default(data, "x", grid_size=40)
    return ExplanationContext(ExplanationConfiguration(base, [feature]))


def _plane_explanation(class_values: dict[str, np.ndarray]) -> FGXplanation:
    grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.arange(3)})
    predictions = PredictionHyperPlane(grid, class_values)
    return FGXplanation(predictions, HyperPlane(grid, np.ones(grid.shape())))


def _probabilities() -> dict[str, np.ndarray]:
    positive = np.arange(6, dtype=float) / 10.0
    return {"negative": 1.0 - positive, "positive": positive}


def test_for_class_of_class_arrays_matches_the_cell_dictionaries() -> None:
    explanation = _plane_explanation(_probabilities())
    from_cells = FGXplanation(
        HyperPlane(explanation.predictions.grid(), explanation.predictions._values.copy()),
        explanation.weights,
    )

    for c in ("negative", "positive", 0, 1, -1):
        selected = explanation.for_class(c).predictions._values
        assert selected.dtype == float
        assert selected.tobytes() == from_cells.for_class(c).predictions._values.tobytes()


def test_for_class_of_class_arrays_does_not_build_the_cells() -> None:
    explanation = _plane_explanation(_probabilities())

    values = explanation.for_class(1).predictions._values

    np.testing.assert_allclose(values, [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]])
    assert explanation.predictions._cells is None
    assert values.flags.writeable


def test_for_class_of_integer_or_text_predictions_edge_case() -> None:
    integers = _plane_explanation({"target": np.arange(6)}).for_class("target")
    texts = _plane_explanation({"label": np.array(list("abcdef"))}).for_class("label")

    np.testing.assert_array_equal(integers.predictions._values, np.arange(6.0).reshape(2, 3))
    assert texts.predictions._values.dtype == object
    assert texts.predictions._values.tolist() == [["a", "b", "c"], ["d", "e", "f"]]


def test_for_class_of_class_arrays_rejects_unknown_classes() -> None:
    explanation = _plane_explanation(_probabilities())

    with pytest.raises(KeyError):
        explanation.for_class("missing")
    with pytest.raises(IndexError):
        explanation.for_class(2)


def test_for_point_of_class_arrays_keeps_one_array_per_class() -> None:
    explanation = _plane_explanation(_probabilities())

    point = explanation.for_point(2)

    assert isinstance(point.predictions, PredictionHyperPlane)
    assert point.predictions[1] == {"negative": 0.5, "positive": 0.5}
    assert explanation.predictions._cells is None


def test_for_grid_point_of_class_arrays_keeps_one_array_per_class() -> None:
    explanation = _plane_explanation(_probabilities())

    grid_point = explanation.for_grid_point(1)

    assert isinstance(grid_point.predictions, PredictionHyperPlane)
    np.testing.assert_allclose(grid_point.predictions.class_values("positive"), [0.3, 0.4, 0.5])
    assert explanation.predictions._cells is None
