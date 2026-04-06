"""Tests for kernel density estimation distributions."""

import math

import numpy as np
import pytest

from fgx.mathing.distributing.sampling.KDEDistribution import KDEDistribution
from fgx.mathing.distributing.sampling.WeightedKDEDistribution import WeightedKDEDistribution
from fgx.mathing.locating.kernelling.EpanechnikovKernel import EpanechnikovKernel
from fgx.mathing.locating.kernelling.GaussianKernel import GaussianKernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_kde_distribution_uses_the_kernel_for_density_and_moments() -> None:
    """Ensure KDE distributions expose the expected density, cumulative probability, and moments."""
    distribution = KDEDistribution(
        points=np.array([-1.0, 1.0]),
        kernel=GaussianKernel(bandwidth=1.0),
    )

    assert distribution.mean() == pytest.approx(0.0)
    assert distribution.variance() == pytest.approx(2.0)
    assert distribution.pdf(0.0) == pytest.approx(math.exp(-0.5) / math.sqrt(2.0 * math.pi))
    assert distribution.cdf(0.0) == pytest.approx(0.5)
    assert distribution.support() == (-math.inf, math.inf)


def test_kde_distribution_supports_finite_support_kernels() -> None:
    """Ensure KDE distributions expose finite support when the kernel support is finite."""
    distribution = KDEDistribution(
        points=np.array([1.0, 3.0]),
        kernel=EpanechnikovKernel(bandwidth=2.0),
    )

    assert distribution.support() == pytest.approx((-1.0, 5.0))
    assert distribution.cdf(-2.0) == pytest.approx(0.0)
    assert distribution.cdf(6.0) == pytest.approx(1.0)


def test_weighted_kde_distribution_uses_weights_and_max_weight_metadata() -> None:
    """Ensure weighted KDE distributions normalize weights while exposing the comparison scale."""
    distribution = WeightedKDEDistribution(
        points=np.array([0.0, 2.0]),
        weights=np.array([1.0, 3.0]),
        kernel=GaussianKernel(bandwidth=1.0),
        max_weight=5.0,
    )

    assert distribution.mean() == pytest.approx(1.5)
    assert distribution.max_weight == pytest.approx(5.0)
    assert distribution.pdf(2.0) > distribution.pdf(0.0)


def test_kde_distribution_sampling_is_reproducible_with_the_shared_generator() -> None:
    """Ensure KDE sampling is reproducible when the caller passes a seeded RandomGenerator."""
    distribution = KDEDistribution(
        points=np.array([0.0]),
        kernel=GaussianKernel(bandwidth=1.0),
    )

    left_samples = distribution.sample(size=3, generator=RandomGenerator(seed=12))
    right_samples = distribution.sample(size=3, generator=RandomGenerator(seed=12))

    assert np.allclose(left_samples, right_samples)


def test_weighted_kde_distribution_rejects_invalid_weight_scales() -> None:
    """Ensure weighted KDE distributions reject max_weight values smaller than the observed weights."""
    with pytest.raises(ValueError):
        WeightedKDEDistribution(
            points=np.array([0.0, 1.0]),
            weights=np.array([1.0, 2.0]),
            kernel=GaussianKernel(bandwidth=1.0),
            max_weight=1.5,
        )
