"""Tests for the ExponentialDistribution class."""

import math

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing.ExponentialDistribution import ExponentialDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_exponential_distribution_exposes_expected_statistics() -> None:
    """Ensure the exponential distribution returns the expected analytic statistics."""
    distribution = ExponentialDistribution(rate=2.0)

    assert distribution.mean() == pytest.approx(0.5)
    assert distribution.variance() == pytest.approx(0.25)
    assert distribution.pdf(np.array([-1.0, 0.0, 1.0])).tolist() == pytest.approx([0.0, 2.0, 2.0 * math.exp(-2.0)])
    assert distribution.cdf(np.array([-1.0, 0.0, 1.0])).tolist() == pytest.approx([0.0, 0.0, 1.0 - math.exp(-2.0)])
    assert distribution.percentile(1.0) == math.inf
    assert distribution.max_pdf() == pytest.approx(2.0)
    assert distribution.support() == (0.0, math.inf)


def test_exponential_distribution_sampling_matches_random_generator() -> None:
    """Ensure exponential sampling reuses the shared random generator implementation."""
    distribution = ExponentialDistribution(rate=2.5)
    generator = RandomGenerator(seed=9)
    reference = RandomGenerator(seed=9)

    samples = distribution.sample(size=3, generator=generator)

    assert np.allclose(samples, np.array([reference.exponential(2.5) for _ in range(3)]))


def test_exponential_distribution_validates_rate_parameter() -> None:
    """Ensure non-positive exponential rates are rejected."""
    with pytest.raises(ValueError):
        ExponentialDistribution(rate=0.0)
