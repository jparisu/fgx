from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.sampling import WeightedKDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.randoming import RandomGenerator


def _samples() -> np.ndarray:
    return np.array([0.0, 1.0, 2.0])


def _weights() -> np.ndarray:
    return np.array([1.0, 3.0, 1.0])


def _kernel() -> GaussianKernel:
    return GaussianKernel(Bandwidth.from_value(1.0))


def test_constructor_stores_weights() -> None:
    distribution = WeightedKDEDistribution(_samples(), _kernel(), _weights())

    assert distribution.weights.shape == (3,)
    assert distribution.max_weight() == pytest.approx(3.0)


def test_weighted_mean_variance_median_and_mode_follow_weights() -> None:
    distribution = WeightedKDEDistribution(_samples(), _kernel(), _weights())
    samples = _samples()
    weights = _weights()
    expected_mean = np.average(samples, weights=weights)
    expected_variance = np.average((samples - expected_mean) ** 2, weights=weights)

    assert np.allclose(distribution.mean(), np.array([expected_mean]))
    assert np.allclose(distribution.variance(), np.array([expected_variance]))
    assert np.allclose(distribution.median(), np.array([1.0]))
    assert np.allclose(distribution.mode(), np.array([1.0]))


def test_weighted_pdf_is_the_weighted_average_kernel_density() -> None:
    distribution = WeightedKDEDistribution(_samples(), _kernel(), _weights())
    point = np.array([1.0])
    expected = np.average(
        [distribution.kernel.locality(sample, point) for sample in distribution.samples],
        weights=distribution.weights,
    )

    assert distribution.pdf(point) == pytest.approx(float(expected))


def test_weighted_cdf_uses_weighted_empirical_mass() -> None:
    distribution = WeightedKDEDistribution(_samples(), _kernel(), _weights())

    assert distribution.cdf(np.array([0.0])) == pytest.approx(1.0 / 5.0)
    assert distribution.cdf(np.array([1.0])) == pytest.approx(4.0 / 5.0)
    assert distribution.cdf(np.array([3.0])) == pytest.approx(1.0)


def test_weighted_sampling_is_reproducible_and_biases_toward_heavier_points() -> None:
    distribution = WeightedKDEDistribution(_samples(), _kernel(), _weights())

    sample1 = distribution.sample(30, RandomGenerator(seed=15))
    sample2 = distribution.sample(30, RandomGenerator(seed=15))

    assert sample1.shape == (30, 1)
    assert np.allclose(sample1, sample2)
    assert np.count_nonzero(np.isclose(sample1, 1.0)) >= np.count_nonzero(np.isclose(sample1, 0.0))


def test_constructor_rejects_weight_length_mismatch() -> None:
    with pytest.raises(ValueError):
        WeightedKDEDistribution(_samples(), _kernel(), np.array([1.0, 2.0]))


def test_constructor_rejects_negative_weights() -> None:
    with pytest.raises(ValueError):
        WeightedKDEDistribution(_samples(), _kernel(), np.array([1.0, -1.0, 1.0]))


def test_constructor_rejects_all_zero_weights() -> None:
    with pytest.raises(ValueError):
        WeightedKDEDistribution(_samples(), _kernel(), np.array([0.0, 0.0, 0.0]))


def test_weighted_kde_sampling_centers_only_on_positive_weight_rows() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1e-6))
    distribution = WeightedKDEDistribution(_samples(), kernel, np.array([0.0, 0.0, 1.0]))

    drawn = distribution.sample(30, RandomGenerator(2))

    assert np.allclose(drawn, 2.0, atol=0.01)
