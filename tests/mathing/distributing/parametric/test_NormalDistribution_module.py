import numpy as np
import pytest

from fgx.mathing.distributing.parametric.NormalDistribution import NormalDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_normal_distribution_all_methods() -> None:
    d = NormalDistribution(mean=1.0, std=2.0)

    assert d.mean() == 1.0
    assert d.variance() == 4.0
    assert d.std() == 2.0
    assert d.moded() == 1.0
    assert d.median() == 1.0
    assert d.maximum_pdf() == pytest.approx(d.pdf(np.array([1.0]))[0])

    x = np.array([-1.0, 1.0, 3.0])
    pdf = d.pdf(x)
    cdf = d.cdf(x)
    assert pdf.shape == (3,)
    assert cdf.shape == (3,)
    assert cdf[0] < cdf[1] < cdf[2]

    samples = d.random_sample(n=6, rng=RandomGenerator(seed=4))
    assert samples.shape == (6,)


def test_normal_distribution_error_paths() -> None:
    with pytest.raises(ValueError, match="positive"):
        NormalDistribution(mean=0.0, std=0.0)

    d = NormalDistribution(0.0, 1.0)
    with pytest.raises(ValueError, match="ddof"):
        d.variance(ddof=1)
    with pytest.raises(ValueError, match="ddof"):
        d.std(ddof=1)
    with pytest.raises(ValueError, match="n must"):
        d.random_sample(n=0)
