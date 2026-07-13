"""Unit tests for ExplanationSummary aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.summarizing import ExplanationSummary, FeatureKind

_VALUES = np.array([0.0, 1.0, 2.0, 3.0])


def _regression_explanation(locality: str = "uniform"):
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 2.0, 3.0]})
    configuration = ConfigurationContext(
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

    configuration = ConfigurationContext(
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
    configuration = ConfigurationContext(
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
