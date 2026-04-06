"""Tests for histogram-based distributions."""

import numpy as np
import pytest

from fgx.mathing.distributing.sampling.HistogramDistribution import HistogramDistribution
from fgx.mathing.distributing.sampling.WeightedHistogramDistribution import WeightedHistogramDistribution
from fgx.mathing.locating.margining.MarginalLocality import MarginalLocality
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_histogram_distribution_builds_piecewise_uniform_statistics() -> None:
    """Ensure histogram distributions use occupied bins as weighted uniform components."""
    locality = MarginalLocality(edges=[[0.0, 1.0, 2.0]])
    distribution = HistogramDistribution(points=np.array([0.1, 0.2, 1.2, 1.8]), locality=locality)

    assert distribution.mean() == pytest.approx(1.0)
    assert distribution.variance() == pytest.approx(1.0 / 3.0)
    assert distribution.pdf(np.array([-1.0, 0.5, 1.5, 3.0])).tolist() == pytest.approx([0.0, 0.5, 0.5, 0.0])
    assert distribution.cdf(np.array([-1.0, 0.5, 1.5, 3.0])).tolist() == pytest.approx([0.0, 0.25, 0.75, 1.0])
    assert distribution.percentiles(np.array([0.0, 0.5, 1.0])).tolist() == pytest.approx([0.0, 1.0, 2.0])
    assert distribution.max_pdf() == pytest.approx(0.5)
    assert distribution.support() == pytest.approx((0.0, 2.0))


def test_histogram_distribution_sampling_stays_inside_positive_mass_bins() -> None:
    """Ensure histogram sampling draws uniformly inside bins that carry mass."""
    locality = MarginalLocality(edges=[[0.0, 1.0, 2.0]])
    distribution = HistogramDistribution(points=np.array([0.2, 1.4]), locality=locality)

    samples = distribution.sample(size=20, generator=RandomGenerator(seed=4))

    assert np.all(samples >= 0.0)
    assert np.all(samples <= 2.0)


def test_weighted_histogram_distribution_supports_weighted_mass_and_shared_weight_scale() -> None:
    """Ensure weighted histogram distributions normalize weights while keeping max_weight metadata."""
    locality = MarginalLocality(edges=[[0.0, 1.0, 2.0]])
    distribution = WeightedHistogramDistribution(
        points=np.array([0.1, 0.2, 1.2, 1.8]),
        weights=np.array([1.0, 1.0, 3.0, 3.0]),
        locality=locality,
        max_weight=5.0,
    )

    assert distribution.pdf(0.5) == pytest.approx(0.25)
    assert distribution.pdf(1.5) == pytest.approx(0.75)
    assert distribution.max_weight == pytest.approx(5.0)


def test_histogram_distribution_requires_a_one_dimensional_locality() -> None:
    """Ensure histogram distributions reject higher-dimensional marginal localities."""
    locality = MarginalLocality(bins=[2, 2], ranges=[(0.0, 1.0), (0.0, 1.0)])

    with pytest.raises(ValueError):
        HistogramDistribution(points=np.array([0.1, 0.2]), locality=locality)
