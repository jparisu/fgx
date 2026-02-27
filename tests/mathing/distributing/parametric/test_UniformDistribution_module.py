import numpy as np
import pytest

from fgx.mathing.distributing.parametric.UniformDistribution import UniformDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_uniform_distribution_all_methods() -> None:
    d = UniformDistribution(low=-1.0, high=3.0)

    assert d.mean() == 1.0
    assert d.variance() == pytest.approx((4.0**2) / 12.0)
    assert d.moded() == 1.0
    assert d.median() == 1.0
    assert d.maximum_pdf() == 0.25

    x = np.array([-2.0, -1.0, 1.0, 3.0, 4.0])
    np.testing.assert_allclose(d.pdf(x), np.array([0.0, 0.25, 0.25, 0.25, 0.0]))
    np.testing.assert_allclose(d.cdf(x), np.array([0.0, 0.0, 0.5, 1.0, 1.0]))

    samples = d.random_sample(n=5, rng=RandomGenerator(seed=1))
    assert samples.shape == (5,)
    assert np.all(samples >= -1.0)
    assert np.all(samples <= 3.0)


def test_uniform_distribution_error_paths() -> None:
    with pytest.raises(ValueError, match="greater"):
        UniformDistribution(low=2.0, high=2.0)

    d = UniformDistribution(0.0, 1.0)
    with pytest.raises(ValueError, match="ddof"):
        d.variance(ddof=1)
    with pytest.raises(ValueError, match="n must"):
        d.random_sample(n=0)
