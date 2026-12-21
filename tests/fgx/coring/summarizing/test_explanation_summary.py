"""Unit tests for ExplanationSummary aggregation."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.summarizing import ExplanationSummary, FeatureKind

_VALUES = np.array([0.0, 1.0, 2.0, 3.0])


def _regression_explanation(locality: str = "uniform"):
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 2.0, 3.0]})
    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(
            model=lambda frame: frame["x"].to_numpy(float), dataset=dataset
        ),
        [NumericalFeatureConfiguration("x", _VALUES)],
    )
    return ExplanationContext(configuration).generate(locality)


def _classification_explanation(locality: str = "uniform"):
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 2.0, 3.0]})

    def model(frame: pd.DataFrame) -> np.ndarray:
        probability = frame["x"].to_numpy(float) / 3.0
        return np.column_stack([1.0 - probability, probability])

    configuration = ExplanationConfiguration(
        ClassificationBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration("x", _VALUES)],
    )
    return ExplanationContext(configuration).generate(locality)


# ---------------------------------------------------------------------------
# construction / validation
# ---------------------------------------------------------------------------


def test_summary_reports_feature_values_and_kind() -> None:
    summary = ExplanationSummary(_regression_explanation(), "x")
    assert np.allclose(summary.feature_values(), _VALUES)
    assert summary.feature_kind() is FeatureKind.NUMERICAL


def test_summary_unknown_feature_raises() -> None:
    with pytest.raises(ValueError):
        ExplanationSummary(_regression_explanation(), "not_a_feature")


def test_summary_multi_feature_axis_raises() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(
            model=lambda frame: frame["x"].to_numpy(float), dataset=dataset
        ),
        [
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("y", np.array([0.0, 1.0])),
        ],
    )
    explanation = ExplanationContext(configuration).generate("uniform")
    with pytest.raises(ValueError):
        ExplanationSummary(explanation, "x")


# ---------------------------------------------------------------------------
# pdp_curve
# ---------------------------------------------------------------------------


def test_pdp_curve_uniform_equals_feature_values() -> None:
    # model(x)=x and the study feature overrides x, so each candidate's mean is
    # exactly the candidate value under uniform weighting.
    summary = ExplanationSummary(_regression_explanation("uniform"), "x")
    assert np.allclose(summary.pdp_curve().y, _VALUES)


def test_pdp_curve_kernel_is_monotonic_for_monotonic_model() -> None:
    summary = ExplanationSummary(_regression_explanation("kernel"), "x")
    y = summary.pdp_curve().y
    assert np.all(np.diff(y) > 0)


def test_pdp_curve_classification_in_unit_interval() -> None:
    summary = ExplanationSummary(_classification_explanation(), "x")
    y = summary.pdp_curve().y
    assert np.all((y >= 0.0) & (y <= 1.0))


# ---------------------------------------------------------------------------
# ice_curves
# ---------------------------------------------------------------------------


def test_ice_curves_shape_and_normalized_weights() -> None:
    summary = ExplanationSummary(_regression_explanation("kernel"), "x")
    ice = summary.ice_curves()
    assert ice.curves.shape == (3, len(_VALUES))
    assert ice.weights.shape == (3, len(_VALUES))
    assert 0.0 <= ice.weights.min() and ice.weights.max() == pytest.approx(1.0)


def test_ice_curves_uniform_weights_all_one() -> None:
    summary = ExplanationSummary(_regression_explanation("uniform"), "x")
    ice = summary.ice_curves()
    assert np.allclose(ice.weights, 1.0)


# ---------------------------------------------------------------------------
# band
# ---------------------------------------------------------------------------


def test_band_std_brackets_the_curve() -> None:
    summary = ExplanationSummary(_regression_explanation("kernel"), "x")
    band = summary.band("std")
    assert np.all(band.lower <= band.upper)


def test_band_minmax_mode() -> None:
    summary = ExplanationSummary(_regression_explanation("uniform"), "x")
    band = summary.band("minmax")
    assert np.all(band.lower <= band.upper)


def test_band_unknown_mode_raises() -> None:
    summary = ExplanationSummary(_regression_explanation(), "x")
    with pytest.raises(ValueError):
        summary.band("bogus")


def test_band_k_widens_the_envelope() -> None:
    summary = ExplanationSummary(_regression_explanation("kernel"), "x")
    one_sigma = summary.band("std", k=1.0)
    two_sigma = summary.band("std", k=2.0)
    assert np.all(two_sigma.upper >= one_sigma.upper)
    assert np.all(two_sigma.lower <= one_sigma.lower)


# ---------------------------------------------------------------------------
# reliability
# ---------------------------------------------------------------------------


def test_reliability_in_unit_interval_with_peak_one() -> None:
    reliability = ExplanationSummary(_regression_explanation("kernel"), "x").reliability()
    assert reliability.shape == _VALUES.shape
    assert reliability.min() >= 0.0
    assert reliability.max() == pytest.approx(1.0)


def test_reliability_uniform_is_flat() -> None:
    reliability = ExplanationSummary(_regression_explanation("uniform"), "x").reliability()
    assert np.allclose(reliability, 1.0)


# ---------------------------------------------------------------------------
# class selection
# ---------------------------------------------------------------------------


def test_class_selection_changes_curve() -> None:
    explanation = _classification_explanation()
    first = ExplanationSummary(explanation, "x").pdp_curve().y
    other = ExplanationSummary(explanation, "x", class_selector="class_1").pdp_curve().y
    assert not np.allclose(first, other)
    assert np.allclose(first + other, 1.0)


# ---------------------------------------------------------------------------
# hand-built explanations (exact weights)
# ---------------------------------------------------------------------------


def _explanation_from_arrays(
    predictions: np.ndarray, weights: np.ndarray, x: np.ndarray | None = None
):
    from fgx.coring.FGXplanation import FGXplanation
    from fgx.mathing.dataholding import Grid, HyperPlane

    n_values, n_instances = predictions.shape
    axis = np.arange(n_values, dtype=float) if x is None else x
    grid = Grid({"x": axis, "dataset_index": np.arange(n_instances)})
    return FGXplanation(
        HyperPlane(grid, np.asarray(predictions, dtype=float)),
        HyperPlane(grid, np.asarray(weights, dtype=float)),
    )


_PREDICTIONS = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0], [0.0, 5.0, 10.0]])
_WEIGHTS = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0], [0.0, 3.0, 1.0]])


def test_pdp_curve_is_the_weighted_mean_with_nan_where_unsupported() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")

    y = summary.pdp_curve().y

    assert y[0] == pytest.approx((1.0 + 2.0 + 6.0) / 4.0)
    assert np.isnan(y[1])
    assert y[2] == pytest.approx((15.0 + 10.0) / 4.0)


def test_pdp_curve_marginal_outside_the_data_range_is_nan() -> None:
    dataset = pd.DataFrame({"x": np.linspace(0.0, 1.0, 20)})
    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(model=lambda f: f["x"].to_numpy(float), dataset=dataset),
        [NumericalFeatureConfiguration("x", np.array([0.5, 3.0]))],
    )
    explanation = ExplanationContext(configuration).generate("marginal")

    y = ExplanationSummary(explanation, "x").pdp_curve().y

    assert y[0] == pytest.approx(0.5)
    assert np.isnan(y[1])


# ---------------------------------------------------------------------------
# normalization_factor
# ---------------------------------------------------------------------------


def test_normalization_factor_is_the_summed_weight() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")

    np.testing.assert_allclose(summary.normalization_factor(), [4.0, 0.0, 4.0])


def test_normalization_factor_of_uniform_locality_is_the_instance_count() -> None:
    summary = ExplanationSummary(_regression_explanation("uniform"), "x")

    np.testing.assert_allclose(summary.normalization_factor(), np.full(_VALUES.size, 3.0))


def test_normalization_factor_is_zero_without_support_edge_case() -> None:
    weights = np.zeros_like(_PREDICTIONS)
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, weights), "x")

    np.testing.assert_array_equal(summary.normalization_factor(), [0.0, 0.0, 0.0])


def test_normalization_factor_requires_a_single_feature_explanation() -> None:
    from fgx.coring.FGXplanation import FGXplanation
    from fgx.mathing.dataholding import Grid, HyperPlane

    grid = Grid({"x": np.arange(2), "y": np.arange(2), "dataset_index": np.arange(2)})
    explanation = FGXplanation(
        HyperPlane(grid, np.ones((2, 2, 2))), HyperPlane(grid, np.ones((2, 2, 2)))
    )

    with pytest.raises(ValueError, match="single study-feature"):
        ExplanationSummary(explanation, "x").normalization_factor()


# ---------------------------------------------------------------------------
# reliability
# ---------------------------------------------------------------------------


def test_reliability_is_normalization_factor_over_its_maximum() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")

    np.testing.assert_allclose(summary.reliability(), [1.0, 0.0, 1.0])


def test_reliability_ignores_non_finite_mass_for_the_peak_edge_case() -> None:
    weights = np.array([[1.0, 1.0, 2.0], [np.nan, 1.0, 1.0], [0.0, 1.0, 1.0]])
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, weights), "x")

    reliability = summary.reliability()

    np.testing.assert_allclose(reliability[[0, 2]], [1.0, 0.5])
    assert np.isnan(reliability[1])


def test_reliability_is_zero_without_support() -> None:
    weights = np.zeros_like(_PREDICTIONS)
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, weights), "x")

    np.testing.assert_array_equal(summary.reliability(), [0.0, 0.0, 0.0])


def test_reliability_requires_a_known_study_feature() -> None:
    with pytest.raises(ValueError, match="not a grid axis"):
        ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "z").reliability()


# ---------------------------------------------------------------------------
# band
# ---------------------------------------------------------------------------


def test_band_std_is_the_weighted_standard_deviation() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")
    mean = (1.0 + 2.0 + 6.0) / 4.0
    std = np.sqrt(((1.0 - mean) ** 2 + (2.0 - mean) ** 2 + 2.0 * (3.0 - mean) ** 2) / 4.0)

    band = summary.band("std", k=2.0)

    assert band.lower[0] == pytest.approx(mean - 2.0 * std)
    assert band.upper[0] == pytest.approx(mean + 2.0 * std)


def test_band_minmax_spans_only_instances_with_positive_weight() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")

    band = summary.band("minmax")

    assert (band.lower[0], band.upper[0]) == (1.0, 3.0)
    assert (band.lower[2], band.upper[2]) == (5.0, 10.0)


def test_band_is_nan_where_no_instance_has_weight_edge_case() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")

    for mode in ("std", "minmax"):
        band = summary.band(mode)
        assert np.isnan(band.lower[1]) and np.isnan(band.upper[1])


# ---------------------------------------------------------------------------
# ice_curves
# ---------------------------------------------------------------------------


def test_ice_curves_weights_are_divided_by_the_largest_weight() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_PREDICTIONS, _WEIGHTS), "x")

    ice = summary.ice_curves()

    np.testing.assert_allclose(ice.curves, _PREDICTIONS.T)
    np.testing.assert_allclose(ice.weights, _WEIGHTS.T / 3.0)


def test_ice_curves_without_weights_are_zero_edge_case() -> None:
    summary = ExplanationSummary(
        _explanation_from_arrays(_PREDICTIONS, np.zeros_like(_PREDICTIONS)), "x"
    )

    np.testing.assert_array_equal(summary.ice_curves().weights, np.zeros((3, 3)))


def test_ice_curves_require_a_dataset_axis() -> None:
    from fgx.coring.FGXplanation import FGXplanation
    from fgx.mathing.dataholding import Grid, HyperPlane

    grid = Grid({"x": np.arange(2)})
    explanation = FGXplanation(HyperPlane(grid, np.ones(2)), HyperPlane(grid, np.ones(2)))

    with pytest.raises(ValueError, match="dataset_index"):
        ExplanationSummary(explanation, "x").ice_curves()


# ---------------------------------------------------------------------------
# non-finite predictions
# ---------------------------------------------------------------------------

_NAN_PREDICTIONS = np.array([[1.0, 2.0, np.nan], [4.0, 6.0, 8.0], [np.nan, 5.0, 10.0]])


def test_pdp_curve_ignores_non_finite_predictions_without_weight() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_NAN_PREDICTIONS, _WEIGHTS), "x")

    y = summary.pdp_curve().y

    assert np.isnan(y[0])
    assert np.isnan(y[1])
    assert y[2] == pytest.approx((15.0 + 10.0) / 4.0)


def test_band_std_ignores_non_finite_predictions_without_weight() -> None:
    summary = ExplanationSummary(_explanation_from_arrays(_NAN_PREDICTIONS, _WEIGHTS), "x")
    mean = 25.0 / 4.0
    std = np.sqrt((3.0 * (5.0 - mean) ** 2 + (10.0 - mean) ** 2) / 4.0)

    band = summary.band("std")

    assert np.isnan(band.lower[0])
    assert (band.lower[2], band.upper[2]) == pytest.approx((mean - std, mean + std))


def test_m_pdp_keeps_the_bins_without_the_nan_row() -> None:
    x = np.linspace(0.0, 10.0, 50)
    dataset = pd.DataFrame({"x": x, "z": np.where(x == 10.0, np.nan, 1.0)})
    base = RegressionBaseConfiguration(
        model=lambda f: 2.0 * f["x"].to_numpy(float) + f["z"].to_numpy(float), dataset=dataset
    )
    feature = NumericalFeatureConfiguration.from_default(dataset, "x", n_points=5)
    with pytest.warns(UserWarning, match="non-finite"):
        explanation = ExplanationContext(ExplanationConfiguration(base, [feature])).generate(
            "marginal"
        )

    y = ExplanationSummary(explanation, "x").pdp_curve().y

    np.testing.assert_allclose(y[:-1], [1.0, 6.0, 11.0, 16.0])
    assert np.isnan(y[-1])


def test_infinite_predictions_without_weight_raise_no_warning_edge_case() -> None:
    predictions = np.array([[1.0, np.inf], [2.0, 3.0]])
    weights = np.array([[1.0, 0.0], [1.0, 1.0]])
    summary = ExplanationSummary(_explanation_from_arrays(predictions, weights), "x")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = summary.pdp_curve().y
        band = summary.band("std")

    np.testing.assert_allclose(y, [1.0, 2.5])
    np.testing.assert_allclose(band.upper, [1.0, 3.0])


# ---------------------------------------------------------------------------
# predictions stored as one array per class
# ---------------------------------------------------------------------------


def test_summary_reads_the_class_arrays_without_building_cells() -> None:
    explanation = _classification_explanation()

    summary = ExplanationSummary(explanation, "x")

    assert explanation.predictions._cells is None
    np.testing.assert_allclose(summary.pdp_curve().y, 1.0 - _VALUES / 3.0)
