import numpy as np
import pytest

from fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution import KernelWeightedSamplingDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_kernel_weighted_sampling_distribution_all_methods() -> None:
    kernel = GaussianKernel(Bandwidth.build_univariate(1.0))
    d = KernelWeightedSamplingDistribution(samples=np.array([0.0, 1.0]), weights=np.array([1.0, 1.0]), kernel=kernel)

    x = np.array([-1.0, 0.0, 1.0])
    pdf = d.pdf(x)
    cdf = d.cdf(x)

    assert pdf.shape == (3,)
    assert cdf.shape == (3,)
    assert np.all(pdf >= 0)
    assert np.all((0.0 <= cdf) & (cdf <= 1.0))

    assert d.maximum_pdf() >= 0

    samples = d.random_sample(n=4, rng=RandomGenerator(seed=2), samples_per_pdf=100)
    assert samples.shape == (4,)


def test_kernel_weighted_sampling_distribution_error_paths() -> None:
    kernel = GaussianKernel(Bandwidth.build_univariate(1.0))
    d = KernelWeightedSamplingDistribution(samples=np.array([0.0, 1.0]), weights=np.array([1.0, 1.0]), kernel=kernel)

    with pytest.raises(ValueError, match="n must"):
        d.random_sample(n=0)
    with pytest.raises(ValueError, match="samples_per_pdf"):
        d.random_sample(n=1, samples_per_pdf=1)

    kernel_no_bw = GaussianKernel()
    with pytest.raises(ValueError, match="bandwidth"):
        KernelWeightedSamplingDistribution(
            samples=np.array([0.0, 1.0]),
            weights=np.array([1.0, 1.0]),
            kernel=kernel_no_bw,
        )
