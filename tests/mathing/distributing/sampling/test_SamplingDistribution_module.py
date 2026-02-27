import numpy as np
import pytest

from fgx.mathing.distributing.sampling.SamplingDistribution import SamplingDistribution


class DummySamplingDistribution(SamplingDistribution):
    def mean(self) -> float:
        return 0.0

    def variance(self, ddof: int = 0) -> float:
        return 1.0

    def moded(self) -> float:
        return 0.0

    def median(self) -> float:
        return 0.0

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return np.ones_like(x, dtype=float)

    def maximum_pdf(self) -> float:
        return 1.0

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return np.linspace(0.0, 1.0, len(x))

    def random_sample(self, n: int = 1, rng=None) -> np.ndarray:
        return np.zeros(n)

    def mean_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        return (0.0, 1.0)

    def variance_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        return (0.5, 1.5)


def test_sampling_distribution_abstract_and_methods() -> None:
    with pytest.raises(TypeError):
        SamplingDistribution()  # type: ignore[abstract]

    d = DummySamplingDistribution()
    assert d.mean_confidence_interval() == (0.0, 1.0)
    assert d.variance_confidence_interval() == (0.5, 1.5)
