import numpy as np
import pytest

from fgx.mathing.distributing.sampling.MarginalWeightedSamplingDistribution import MarginalWeightedSamplingDistribution
from fgx.mathing.localiting.MarginalDivision import MarginalDivision
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_marginal_weighted_sampling_distribution_all_methods() -> None:
    marginal = MarginalDivision.from_bins(n_bins=2, min_limit=0.0, max_limit=2.0)
    d = MarginalWeightedSamplingDistribution(
        samples=np.array([0.2, 0.8, 1.4]),
        weights=np.array([1.0, 2.0, 1.0]),
        marginal=marginal,
    )

    x = np.array([0.3, 1.6])
    pdf = d.pdf(x)
    cdf = d.cdf(x)

    assert np.all(pdf >= 0)
    assert np.all((0.0 <= cdf) & (cdf <= 1.0))
    assert d.maximum_pdf() >= 0

    samples = d.random_sample(n=5, rng=RandomGenerator(seed=13))
    assert samples.shape == (5,)


def test_marginal_weighted_sampling_distribution_error_paths() -> None:
    marginal = MarginalDivision.from_bins(n_bins=2, min_limit=0.0, max_limit=2.0)

    with pytest.raises(ValueError, match="do not cover"):
        MarginalWeightedSamplingDistribution(
            samples=np.array([10.0]),
            weights=np.array([1.0]),
            marginal=marginal,
        )

    d = MarginalWeightedSamplingDistribution(
        samples=np.array([0.1, 1.1]),
        weights=np.array([1.0, 1.0]),
        marginal=marginal,
    )
    with pytest.raises(ValueError, match="n must"):
        d.random_sample(n=0)
