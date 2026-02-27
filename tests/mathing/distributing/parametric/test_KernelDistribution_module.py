import numpy as np
import pytest

from fgx.mathing.distributing.parametric.KernelDistribution import KernelDensityDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.Kernel import Kernel
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class DummyKernelNoBandwidth(Kernel):
    def _apply(self, x: float) -> float:
        return float(x)


def test_kernel_density_distribution_all_methods() -> None:
    kernel = GaussianKernel(Bandwidth.build_univariate(1.0))
    d = KernelDensityDistribution(kernel=kernel, center=0.5)

    assert d.mean() == 0.5
    assert d.moded() == 0.5
    assert d.median() == 0.5
    assert d.maximum_pdf() > 0

    x = np.array([-1.0, 0.5, 1.0])
    pdf = d.pdf(x)
    cdf = d.cdf(x)
    assert pdf.shape == (3,)
    assert cdf.shape == (3,)
    assert np.all(pdf >= 0)
    assert np.all(np.diff(cdf) >= -1e-8)

    var = d.variance()
    assert var >= 0

    low, high = d._integration_support()
    assert low < high

    samples = d.random_sample(n=5, rng=RandomGenerator(seed=3))
    assert samples.shape == (5,)


def test_kernel_density_distribution_error_paths() -> None:
    with pytest.raises(ValueError, match="bandwidth"):
        KernelDensityDistribution(kernel=DummyKernelNoBandwidth())

    k2d = GaussianKernel(Bandwidth.build_identity(2))
    with pytest.raises(ValueError, match="univariate"):
        KernelDensityDistribution(kernel=k2d)

    d = KernelDensityDistribution(kernel=GaussianKernel(Bandwidth.build_univariate(1.0)))
    with pytest.raises(ValueError, match="ddof"):
        d.variance(ddof=1)
    with pytest.raises(ValueError, match="n must"):
        d.random_sample(n=0)
