"""Tests for the UniformDistribution class."""

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing.UniformDistribution import UniformDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_uniform_distribution_exposes_piecewise_density_and_percentiles() -> None:
    """Ensure the uniform distribution returns the expected density, cumulative values, and percentiles."""
    distribution = UniformDistribution(lower=-2.0, upper=4.0)

    assert distribution.mean() == pytest.approx(1.0)
    assert distribution.variance() == pytest.approx(3.0)
    assert distribution.pdf(np.array([-3.0, 0.0, 5.0])).tolist() == pytest.approx([0.0, 1.0 / 6.0, 0.0])
    assert distribution.cdf(np.array([-3.0, 1.0, 5.0])).tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert distribution.percentiles(np.array([0.0, 0.25, 1.0])).tolist() == pytest.approx([-2.0, -0.5, 4.0])
    assert distribution.max_pdf() == pytest.approx(1.0 / 6.0)


def test_uniform_distribution_sampling_stays_within_bounds() -> None:
    """Ensure uniform samples always stay inside the configured interval."""
    distribution = UniformDistribution(lower=1.0, upper=2.0)

    samples = distribution.sample(size=32, generator=RandomGenerator(seed=5))

    assert np.all(samples >= 1.0)
    assert np.all(samples <= 2.0)


def test_uniform_distribution_validates_bounds_and_percentiles() -> None:
    """Ensure invalid constructor bounds and probabilities are rejected."""
    with pytest.raises(ValueError):
        UniformDistribution(lower=3.0, upper=3.0)

    distribution = UniformDistribution(lower=0.0, upper=1.0)

    with pytest.raises(ValueError):
        distribution.percentile(1.5)
