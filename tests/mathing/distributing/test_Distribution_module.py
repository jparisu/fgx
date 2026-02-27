import numpy as np
import pytest

from fgx.mathing.distributing.Distribution import Distribution


class DummyDistribution(Distribution):
    def mean(self) -> float:
        return 2.0

    def variance(self, ddof: int = 0) -> float:
        return 9.0 - ddof

    def moded(self) -> float:
        return 1.0

    def median(self) -> float:
        return 2.0

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return np.ones_like(x, dtype=float)

    def maximum_pdf(self) -> float:
        return 1.0

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return np.linspace(0.0, 1.0, len(x))

    def random_sample(self, n: int = 1, rng=None) -> np.ndarray:
        return np.arange(n, dtype=float)


def test_distribution_abstract_and_base_std() -> None:
    with pytest.raises(TypeError):
        Distribution()  # type: ignore[abstract]

    d = DummyDistribution()
    assert d.mean() == 2.0
    assert d.variance(ddof=1) == 8.0
    assert d.std(ddof=0) == 3.0
    assert d.moded() == 1.0
    assert d.median() == 2.0
    np.testing.assert_array_equal(d.pdf(np.array([1.0, 2.0])), np.array([1.0, 1.0]))
    assert d.maximum_pdf() == 1.0
    np.testing.assert_allclose(d.cdf(np.array([1.0, 2.0])), np.array([0.0, 1.0]))
    np.testing.assert_array_equal(d.random_sample(3), np.array([0.0, 1.0, 2.0]))
