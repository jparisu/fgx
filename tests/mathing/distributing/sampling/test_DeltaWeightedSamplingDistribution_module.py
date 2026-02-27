import numpy as np
import pytest

from fgx.mathing.distributing.sampling.DeltaWeightedSamplingDistribution import DeltaWeightedSamplingDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def _dist() -> DeltaWeightedSamplingDistribution:
    return DeltaWeightedSamplingDistribution(samples=np.array([0.0, 1.0, 1.0]), weights=np.array([1.0, 2.0, 1.0]))


def test_delta_weighted_sampling_distribution_all_methods() -> None:
    d = _dist()

    x = np.array([0.0, 0.5, 1.0])
    pdf = d.pdf(x)
    cdf = d.cdf(x)

    assert pdf[0] > 0
    assert pdf[1] == 0
    assert pdf[2] > 0
    assert np.all(np.diff(cdf) >= -1e-8)

    assert d.maximum_pdf() == pytest.approx(max(d._probabilities))

    samples = d.random_sample(n=5, rng=RandomGenerator(seed=11))
    assert samples.shape == (5,)
    assert set(samples.tolist()).issubset({0.0, 1.0})


def test_delta_weighted_sampling_distribution_random_sample_error() -> None:
    d = _dist()
    with pytest.raises(ValueError, match="n must"):
        d.random_sample(n=0)
