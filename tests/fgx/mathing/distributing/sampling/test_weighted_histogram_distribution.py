from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.sampling import WeightedHistogramDistribution
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator


def _samples() -> np.ndarray:
    return np.array([0.1, 0.2, 0.9])


def _weights() -> np.ndarray:
    return np.array([1.0, 3.0, 1.0])


def _locality() -> MarginalLocality:
    return MarginalLocality(
        bin_limits=[np.array([0.0, 0.5, 1.0])],
        smoothness=0.0,
    )


def test_constructor_stores_weights() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), _weights())

    assert distribution.weights.shape == (3,)
    assert distribution.max_weight() == pytest.approx(3.0)


def test_weighted_mean_variance_and_median_follow_weights() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), _weights())
    samples = _samples()
    weights = _weights()
    expected_mean = np.average(samples, weights=weights)
    expected_variance = np.average((samples - expected_mean) ** 2, weights=weights)

    assert np.allclose(distribution.mean(), np.array([expected_mean]))
    assert np.allclose(distribution.variance(), np.array([expected_variance]))
    assert np.allclose(distribution.median(), np.array([0.2]))


def test_weighted_percentiles_follow_weighted_empirical_ordering() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), _weights())

    assert np.allclose(distribution.percentiles([0.0, 0.5, 1.0]), np.array([0.1, 0.2, 0.9]))


def test_weighted_pdf_uses_weighted_bin_mass() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), _weights())

    assert distribution.pdf(np.array([0.15])) == pytest.approx(4.0 / (5.0 * 0.5))
    assert distribution.pdf(np.array([0.75])) == pytest.approx(1.0 / (5.0 * 0.5))


def test_weighted_cdf_uses_weighted_empirical_mass() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), _weights())

    assert distribution.cdf(np.array([0.15])) == pytest.approx(1.0 / 5.0)
    assert distribution.cdf(np.array([0.20])) == pytest.approx(4.0 / 5.0)
    assert distribution.cdf(np.array([1.00])) == pytest.approx(1.0)


def test_weighted_sampling_is_reproducible_and_biases_toward_heavier_points() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), _weights())

    sample1 = distribution.sample(20, RandomGenerator(seed=12))
    sample2 = distribution.sample(20, RandomGenerator(seed=12))

    assert sample1.shape == (20, 1)
    assert np.allclose(sample1, sample2)
    assert np.count_nonzero(np.isclose(sample1, 0.2)) >= np.count_nonzero(np.isclose(sample1, 0.1))


def test_constructor_rejects_weight_length_mismatch() -> None:
    with pytest.raises(ValueError):
        WeightedHistogramDistribution(_samples(), _locality(), np.array([1.0, 2.0]))


def test_constructor_rejects_negative_weights() -> None:
    with pytest.raises(ValueError):
        WeightedHistogramDistribution(_samples(), _locality(), np.array([1.0, -1.0, 1.0]))


def test_constructor_rejects_all_zero_weights() -> None:
    with pytest.raises(ValueError):
        WeightedHistogramDistribution(_samples(), _locality(), np.array([0.0, 0.0, 0.0]))


def test_weighted_sampling_never_draws_zero_weight_rows() -> None:
    distribution = WeightedHistogramDistribution(_samples(), _locality(), np.array([0.0, 1.0, 0.0]))

    drawn = distribution.sample(50, 4)

    assert np.allclose(drawn, distribution.samples[1])
