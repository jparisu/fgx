"""Unit tests for the N-dimensional ExplanationSummary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext, FGXplanation
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.explaining.summarizing import ExplanationSummary
from fgx.mathing.dataholding import Grid, HyperPlane

_X = np.array([0.0, 1.0])
_Y = np.array([10.0, 20.0, 30.0])

# Two study features (x: 2 values, y: 2 values) and three instances.
_PREDICTIONS = np.array(
    [
        [[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]],
        [[0.0, 5.0, 10.0], [2.0, 2.0, 2.0]],
    ]
)
_WEIGHTS = np.array(
    [
        [[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]],
        [[0.0, 3.0, 1.0], [1.0, 0.0, 0.0]],
    ]
)


def _explanation(predictions: np.ndarray, weights: np.ndarray) -> FGXplanation:
    """Return an explanation over ``[x, y, dataset_index]`` with exact weights."""
    n_x, n_y, n_instances = predictions.shape
    grid = Grid(
        {
            "x": np.arange(n_x, dtype=float),
            "y": np.arange(n_y, dtype=float) * 10.0,
            "dataset_index": np.arange(n_instances),
        }
    )
    return FGXplanation(
        HyperPlane(grid, np.asarray(predictions, dtype=float)),
        HyperPlane(grid, np.asarray(weights, dtype=float)),
    )


def _dataset() -> pd.DataFrame:
    return pd.DataFrame({"x": [0.0, 1.0, 0.5], "y": [10.0, 30.0, 20.0], "z": [1.0, 2.0, 6.0]})


def _configuration(base: RegressionBaseConfiguration | ClassificationBaseConfiguration):
    return ExplanationConfiguration(
        base,
        [NumericalFeatureConfiguration("x", _X), NumericalFeatureConfiguration("y", _Y)],
    )


def _regression_explanation(locality: str = "uniform") -> FGXplanation:
    """``f = x * y + z`` with x and y studied."""

    def model(frame: pd.DataFrame) -> np.ndarray:
        return (frame["x"] * frame["y"] + frame["z"]).to_numpy(float)

    base = RegressionBaseConfiguration(model=model, dataset=_dataset())
    return ExplanationContext(_configuration(base)).generate(locality)


def _classification_explanation(locality: str = "uniform") -> FGXplanation:
    def model(frame: pd.DataFrame) -> np.ndarray:
        probability = frame["x"].to_numpy(float) * frame["y"].to_numpy(float) / 30.0
        return np.column_stack([1.0 - probability, probability])

    base = ClassificationBaseConfiguration(model=model, dataset=_dataset())
    return ExplanationContext(_configuration(base)).generate(locality)


def _values(plane: HyperPlane) -> np.ndarray:
    return np.asarray(plane._values, dtype=float)


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_summary_accepts_two_study_features() -> None:
    summary = ExplanationSummary(_regression_explanation())
    assert summary.pdp().shape() == (2, 3)


def test_summary_accepts_one_study_feature() -> None:
    grid = Grid({"x": _X, "dataset_index": np.arange(2)})
    explanation = FGXplanation(HyperPlane(grid, np.ones((2, 2))), HyperPlane(grid, np.ones((2, 2))))
    assert ExplanationSummary(explanation).pdp().shape() == (2,)


def test_summary_requires_the_dataset_axis_last() -> None:
    grid = Grid({"dataset_index": np.arange(2), "x": _X})
    explanation = FGXplanation(HyperPlane(grid, np.ones((2, 2))), HyperPlane(grid, np.ones((2, 2))))
    with pytest.raises(ValueError, match="dataset_index"):
        ExplanationSummary(explanation)


def test_summary_requires_a_dataset_axis() -> None:
    grid = Grid({"x": _X})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))
    with pytest.raises(ValueError, match="dataset_index"):
        ExplanationSummary(explanation)


def test_summary_requires_a_study_feature_axis_error_case() -> None:
    grid = Grid({"dataset_index": np.arange(3)})
    explanation = FGXplanation(HyperPlane(grid, np.ones(3)), HyperPlane(grid, np.ones(3)))
    with pytest.raises(ValueError, match="study-feature"):
        ExplanationSummary(explanation)


def test_summary_unknown_class_raises() -> None:
    with pytest.raises(KeyError):
        ExplanationSummary(_classification_explanation(), class_selector="not_a_class")


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def test_grid_holds_the_study_features_in_order() -> None:
    grid = ExplanationSummary(_regression_explanation()).grid()
    assert grid.keys() == ("x", "y")


def test_grid_keeps_the_study_feature_values() -> None:
    grid = ExplanationSummary(_regression_explanation()).grid()
    np.testing.assert_array_equal(grid["x"], _X)
    np.testing.assert_array_equal(grid["y"], _Y)


def test_grid_is_shared_by_every_study_grid_result_edge_case() -> None:
    summary = ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS))
    lower, upper = summary.band()
    planes = [summary.pdp(), summary.normalization_factor(), summary.reliability(), lower, upper]
    assert all(plane.grid() is summary.grid() for plane in planes)


def test_grid_of_an_explanation_without_study_feature_raises() -> None:
    grid = Grid({"dataset_index": np.arange(2)})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))
    with pytest.raises(ValueError):
        ExplanationSummary(explanation).grid()


# ---------------------------------------------------------------------------
# pdp
# ---------------------------------------------------------------------------


def test_pdp_is_the_weighted_mean_at_every_grid_point() -> None:
    pdp = _values(ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).pdp())

    assert pdp[0, 0] == pytest.approx((1.0 + 2.0 + 6.0) / 4.0)
    assert pdp[1, 0] == pytest.approx((15.0 + 10.0) / 4.0)
    assert pdp[1, 1] == pytest.approx(2.0)


def test_pdp_uniform_is_the_model_plus_the_mean_of_the_other_feature() -> None:
    pdp = _values(ExplanationSummary(_regression_explanation("uniform")).pdp())

    expected = np.multiply.outer(_X, _Y) + _dataset()["z"].mean()
    np.testing.assert_allclose(pdp, expected)


def test_pdp_is_nan_where_no_instance_has_weight_edge_case() -> None:
    pdp = _values(ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).pdp())
    assert np.isnan(pdp[0, 1])


def test_pdp_ignores_non_finite_predictions_without_weight_edge_case() -> None:
    predictions = _PREDICTIONS.copy()
    predictions[1, 1, 1:] = np.nan
    pdp = _values(ExplanationSummary(_explanation(predictions, _WEIGHTS)).pdp())
    assert pdp[1, 1] == pytest.approx(2.0)


def test_pdp_classification_classes_sum_to_one() -> None:
    explanation = _classification_explanation("kernel")
    first = _values(ExplanationSummary(explanation, class_selector="class_0").pdp())
    second = _values(ExplanationSummary(explanation, class_selector="class_1").pdp())
    np.testing.assert_allclose(first + second, 1.0)


def test_pdp_reads_the_class_arrays_without_building_cells() -> None:
    explanation = _classification_explanation()

    pdp = _values(ExplanationSummary(explanation, class_selector=1).pdp())

    assert explanation.predictions._cells is None
    np.testing.assert_allclose(pdp, np.multiply.outer(_X, _Y) / 30.0)


# ---------------------------------------------------------------------------
# ice
# ---------------------------------------------------------------------------


def test_ice_is_the_prediction_of_every_cell() -> None:
    explanation = _explanation(_PREDICTIONS, _WEIGHTS)
    ice = ExplanationSummary(explanation).ice()
    assert ice.grid() is explanation.predictions.grid()
    np.testing.assert_allclose(_values(ice), _PREDICTIONS)


def test_ice_of_classification_is_the_selected_class() -> None:
    explanation = _classification_explanation()
    ice = _values(ExplanationSummary(explanation, class_selector="class_1").ice())
    assert ice.shape == (2, 3, 3)
    np.testing.assert_allclose(ice[:, :, 0], np.multiply.outer(_X, _Y) / 30.0)


def test_ice_keeps_non_finite_predictions_edge_case() -> None:
    predictions = _PREDICTIONS.copy()
    predictions[0, 0, 0] = np.inf
    ice = _values(ExplanationSummary(_explanation(predictions, _WEIGHTS)).ice())
    assert np.isinf(ice[0, 0, 0])


def test_ice_of_an_unknown_class_raises() -> None:
    with pytest.raises(IndexError):
        ExplanationSummary(_classification_explanation(), class_selector=5).ice()


# ---------------------------------------------------------------------------
# ice_weights
# ---------------------------------------------------------------------------


def test_ice_weights_are_divided_by_the_largest_weight() -> None:
    explanation = _explanation(_PREDICTIONS, _WEIGHTS)
    weights = ExplanationSummary(explanation).ice_weights()
    assert weights.grid() is explanation.weights.grid()
    np.testing.assert_allclose(_values(weights), _WEIGHTS / 3.0)


def test_ice_weights_of_uniform_locality_are_all_one() -> None:
    weights = _values(ExplanationSummary(_regression_explanation("uniform")).ice_weights())
    np.testing.assert_allclose(weights, 1.0)


def test_ice_weights_without_weights_are_zero_edge_case() -> None:
    summary = ExplanationSummary(_explanation(_PREDICTIONS, np.zeros_like(_WEIGHTS)))
    np.testing.assert_array_equal(_values(summary.ice_weights()), np.zeros_like(_WEIGHTS))


def test_ice_weights_of_an_explanation_without_dataset_axis_raise() -> None:
    grid = Grid({"x": _X, "y": _X})
    explanation = FGXplanation(HyperPlane(grid, np.ones((2, 2))), HyperPlane(grid, np.ones((2, 2))))
    with pytest.raises(ValueError, match="dataset_index"):
        ExplanationSummary(explanation).ice_weights()


# ---------------------------------------------------------------------------
# normalization_factor
# ---------------------------------------------------------------------------


def test_normalization_factor_is_the_summed_weight() -> None:
    factor = ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).normalization_factor()
    np.testing.assert_allclose(_values(factor), [[4.0, 0.0], [4.0, 1.0]])


def test_normalization_factor_of_uniform_locality_is_the_instance_count() -> None:
    factor = ExplanationSummary(_regression_explanation("uniform")).normalization_factor()
    np.testing.assert_allclose(_values(factor), np.full((2, 3), 3.0))


def test_normalization_factor_is_zero_without_support_edge_case() -> None:
    summary = ExplanationSummary(_explanation(_PREDICTIONS, np.zeros_like(_WEIGHTS)))
    np.testing.assert_array_equal(_values(summary.normalization_factor()), np.zeros((2, 2)))


def test_normalization_factor_of_a_grid_without_dataset_axis_raises() -> None:
    grid = Grid({"x": _X})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))
    with pytest.raises(ValueError, match="dataset_index"):
        ExplanationSummary(explanation).normalization_factor()


# ---------------------------------------------------------------------------
# reliability
# ---------------------------------------------------------------------------


def test_reliability_is_normalization_factor_over_its_maximum() -> None:
    reliability = ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).reliability()
    np.testing.assert_allclose(_values(reliability), [[1.0, 0.0], [1.0, 0.25]])


def test_reliability_of_uniform_locality_is_flat() -> None:
    reliability = ExplanationSummary(_regression_explanation("uniform")).reliability()
    np.testing.assert_allclose(_values(reliability), 1.0)


def test_reliability_ignores_non_finite_mass_for_the_peak_edge_case() -> None:
    weights = _WEIGHTS.copy()
    weights[0, 1, 0] = np.nan
    reliability = _values(ExplanationSummary(_explanation(_PREDICTIONS, weights)).reliability())
    assert np.isnan(reliability[0, 1])
    np.testing.assert_allclose(reliability[1], [1.0, 0.25])


def test_reliability_is_zero_without_support() -> None:
    summary = ExplanationSummary(_explanation(_PREDICTIONS, np.zeros_like(_WEIGHTS)))
    np.testing.assert_array_equal(_values(summary.reliability()), np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# band
# ---------------------------------------------------------------------------


def test_band_std_is_the_weighted_standard_deviation() -> None:
    mean = (1.0 + 2.0 + 6.0) / 4.0
    std = np.sqrt(((1.0 - mean) ** 2 + (2.0 - mean) ** 2 + 2.0 * (3.0 - mean) ** 2) / 4.0)

    lower, upper = ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).band("std", k=2.0)

    assert _values(lower)[0, 0] == pytest.approx(mean - 2.0 * std)
    assert _values(upper)[0, 0] == pytest.approx(mean + 2.0 * std)


def test_band_minmax_spans_only_instances_with_positive_weight() -> None:
    lower, upper = ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).band("minmax")

    assert (_values(lower)[0, 0], _values(upper)[0, 0]) == (1.0, 3.0)
    assert (_values(lower)[1, 0], _values(upper)[1, 0]) == (5.0, 10.0)
    assert (_values(lower)[1, 1], _values(upper)[1, 1]) == (2.0, 2.0)


def test_band_is_nan_where_no_instance_has_weight_edge_case() -> None:
    summary = ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS))
    for mode in ("std", "minmax"):
        lower, upper = summary.band(mode)
        assert np.isnan(_values(lower)[0, 1]) and np.isnan(_values(upper)[0, 1])


def test_band_k_widens_the_envelope() -> None:
    summary = ExplanationSummary(_regression_explanation("kernel"))
    one_lower, one_upper = summary.band("std", k=1.0)
    two_lower, two_upper = summary.band("std", k=2.0)
    assert np.all(_values(two_upper) >= _values(one_upper))
    assert np.all(_values(two_lower) <= _values(one_lower))


def test_band_unknown_mode_raises() -> None:
    with pytest.raises(ValueError, match="band mode"):
        ExplanationSummary(_explanation(_PREDICTIONS, _WEIGHTS)).band("bogus")


# ---------------------------------------------------------------------------
# default class
# ---------------------------------------------------------------------------


def _binary_explanation(class_names: list[str]) -> FGXplanation:
    data = pd.DataFrame({"x": np.linspace(0.0, 1.0, 10)})
    width = len(class_names)

    def model(X: pd.DataFrame) -> np.ndarray:
        positive = X["x"].to_numpy()
        columns = [1.0 - positive, positive] if width == 2 else [positive / 2] * width
        return np.column_stack(columns)

    base = ClassificationBaseConfiguration(model, data, class_names=class_names)
    feature = NumericalFeatureConfiguration("x", np.array([0.2, 0.8]))
    return ExplanationContext(ExplanationConfiguration(base, [feature])).generate("uniform")


def test_binary_classifier_defaults_to_its_second_class() -> None:
    summary = ExplanationSummary(_binary_explanation(["no", "yes"]))

    np.testing.assert_allclose(summary.pdp().values(), [0.2, 0.8])


def test_explicit_class_selector_overrides_the_default() -> None:
    summary = ExplanationSummary(_binary_explanation(["no", "yes"]), class_selector="no")

    np.testing.assert_allclose(summary.pdp().values(), [0.8, 0.2])


def test_three_classes_default_to_the_first_class_edge_case() -> None:
    explanation = _binary_explanation(["a", "b", "c"])

    np.testing.assert_allclose(ExplanationSummary(explanation).pdp().values(), [0.1, 0.4])
    np.testing.assert_allclose(
        ExplanationSummary(explanation, class_selector="a").pdp().values(), [0.1, 0.4]
    )


def test_unknown_class_selector_raises() -> None:
    with pytest.raises(KeyError):
        ExplanationSummary(_binary_explanation(["no", "yes"]), class_selector="maybe")
