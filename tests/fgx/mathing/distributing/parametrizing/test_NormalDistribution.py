"""Tests for the NormalDistribution class."""

import math

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing.NormalDistribution import NormalDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_normal_distribution_exposes_analytic_statistics() -> None:
    """Ensure the normal distribution returns the expected analytic statistics."""
    distribution = NormalDistribution(mean=2.0, std=3.0)

    assert distribution.mean() == pytest.approx(2.0)
    assert distribution.variance() == pytest.approx(9.0)
    assert distribution.std() == pytest.approx(3.0)
    assert distribution.pdf(2.0) == pytest.approx(1.0 / (3.0 * math.sqrt(2.0 * math.pi)))
    assert distribution.cdf(2.0) == pytest.approx(0.5)
    assert distribution.percentile(0.5) == pytest.approx(2.0)
    assert distribution.max_pdf() == pytest.approx(distribution.pdf(2.0))


def test_normal_distribution_support_and_confidence_intervals_follow_expected_rules() -> None:
    """Ensure the normal distribution reports unbounded support and explicit-sample confidence intervals."""
    distribution = NormalDistribution(mean=0.0, std=2.0)

    assert distribution.support() == (-math.inf, math.inf)

    lower, upper = distribution.confidence_interval_mean(confidence=0.95, sample_size=25)

    assert lower == pytest.approx(-0.783985)
    assert upper == pytest.approx(0.783985)

    with pytest.raises(ValueError):
        distribution.confidence_interval_mean()


def test_normal_distribution_sampling_is_reproducible_with_random_generator() -> None:
    """Ensure the normal distribution delegates sampling through the shared random generator."""
    distribution = NormalDistribution(mean=1.5, std=0.25)
    generator = RandomGenerator(seed=17)
    reference = RandomGenerator(seed=17)

    samples = distribution.sample(size=4, generator=generator)

    assert np.allclose(
        samples,
        np.array([reference.gaussian(mu=1.5, sigma=0.25) for _ in range(4)]),
    )
