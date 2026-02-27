import numpy as np

from fgx.mathing.distributing.sampling.DeltaWeightedSamplingDistribution import DeltaWeightedSamplingDistribution
from fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution import KernelWeightedSamplingDistribution
from fgx.mathing.distributing.sampling.MarginalWeightedSamplingDistribution import MarginalWeightedSamplingDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.mathing.localiting.MarginalDivision import MarginalDivision
from fgx.mathing.randoming.RandomGenerator import RandomGenerator

SAMPLES = np.array([0.0, 1.0, 2.0, 2.0])
WEIGHTS = np.array([1.0, 1.0, 2.0, 2.0])


def test_delta_weighted_sampling_distribution_statistics_and_sampling() -> None:
    dist = DeltaWeightedSamplingDistribution(samples=SAMPLES, weights=WEIGHTS)

    assert dist.mean() == 1.5
    assert dist.moded() == 2.0
    assert dist.median() == 2.0
    assert dist.maximum_pdf() > 0

    x = np.array([0.0, 1.5, 2.0])
    pdf = dist.pdf(x)
    cdf = dist.cdf(x)

    assert pdf[0] > 0
    assert pdf[1] == 0
    assert pdf[2] > 0
    assert np.all(np.diff(cdf) >= 0)

    sampled = dist.random_sample(n=5, rng=RandomGenerator(seed=42))
    assert sampled.shape == (5,)


def test_kernel_weighted_sampling_distribution_outputs_are_valid() -> None:
    kernel = GaussianKernel(Bandwidth.build_univariate(0.5))
    dist = KernelWeightedSamplingDistribution(samples=SAMPLES, weights=WEIGHTS, kernel=kernel)

    grid = np.linspace(-1.0, 3.0, 20)
    pdf = dist.pdf(grid)
    cdf = dist.cdf(grid)

    assert pdf.shape == (20,)
    assert cdf.shape == (20,)
    assert np.all(pdf >= 0)
    assert np.all(np.diff(cdf) >= -1e-8)
    assert 0.0 <= cdf[-1] <= 1.0

    sampled = dist.random_sample(n=4, rng=RandomGenerator(seed=1))
    assert sampled.shape == (4,)


def test_marginal_weighted_sampling_distribution_outputs_are_valid() -> None:
    marginal = MarginalDivision.from_bins(n_bins=3, min_limit=0.0, max_limit=3.0)
    dist = MarginalWeightedSamplingDistribution(samples=SAMPLES, weights=WEIGHTS, marginal=marginal)

    x = np.array([0.1, 1.1, 2.1])
    pdf = dist.pdf(x)
    cdf = dist.cdf(x)

    assert np.all(pdf >= 0)
    assert np.all(np.diff(cdf) >= -1e-8)
    assert dist.maximum_pdf() > 0

    sampled = dist.random_sample(n=6, rng=RandomGenerator(seed=9))
    assert sampled.shape == (6,)
