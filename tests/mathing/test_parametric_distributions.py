import numpy as np
import pytest

from fgx.mathing.distributing.parametric.KernelDistribution import KernelDensityDistribution
from fgx.mathing.distributing.parametric.NormalDistribution import NormalDistribution
from fgx.mathing.distributing.parametric.UniformDistribution import UniformDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_uniform_distribution_basic_properties() -> None:
    dist = UniformDistribution(low=-2.0, high=4.0)
    x = np.array([-3.0, -2.0, 1.0, 4.0, 5.0])

    assert dist.mean() == pytest.approx(1.0)
    assert dist.variance() == pytest.approx(3.0)
    assert dist.maximum_pdf() == pytest.approx(1.0 / 6.0)
    np.testing.assert_allclose(dist.pdf(x), np.array([0.0, 1 / 6, 1 / 6, 1 / 6, 0.0]))
    np.testing.assert_allclose(dist.cdf(x), np.array([0.0, 0.0, 0.5, 1.0, 1.0]))


def test_normal_distribution_pdf_and_sampling() -> None:
    dist = NormalDistribution(mean=0.5, std=2.0)
    x = np.array([0.5])

    assert dist.mean() == pytest.approx(0.5)
    assert dist.std() == pytest.approx(2.0)
    assert dist.variance() == pytest.approx(4.0)
    assert dist.maximum_pdf() == pytest.approx(dist.pdf(x)[0])

    samples = dist.random_sample(n=5, rng=RandomGenerator(seed=123))
    assert samples.shape == (5,)


def test_kernel_density_distribution_behaves_like_centered_kernel() -> None:
    kernel = GaussianKernel(Bandwidth.build_univariate(1.0))
    dist = KernelDensityDistribution(kernel=kernel, center=0.0)

    assert dist.mean() == pytest.approx(0.0)
    assert dist.moded() == pytest.approx(0.0)
    assert dist.maximum_pdf() > 0

    x = np.array([-1.0, 0.0, 1.0])
    pdf = dist.pdf(x)
    cdf = dist.cdf(x)

    assert pdf.shape == (3,)
    assert cdf.shape == (3,)
    assert cdf[0] <= cdf[1] <= cdf[2]

    samples = dist.random_sample(n=4, rng=RandomGenerator(seed=7))
    assert samples.shape == (4,)
