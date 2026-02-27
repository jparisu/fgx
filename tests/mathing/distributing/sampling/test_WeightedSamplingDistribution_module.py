import numpy as np
import pytest

from fgx.mathing.distributing.sampling.WeightedSamplingDistribution import WeightedSamplingDistribution


class TestableWeightedSamplingDistribution(WeightedSamplingDistribution):
    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        return np.zeros_like(x_arr)

    def maximum_pdf(self) -> float:
        return 0.0

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        return np.zeros_like(x_arr)

    def random_sample(self, n: int = 1, rng=None) -> np.ndarray:
        return np.zeros(n)


def _dist() -> TestableWeightedSamplingDistribution:
    return TestableWeightedSamplingDistribution(samples=np.array([1.0, 2.0, 2.0]), weights=np.array([1.0, 1.0, 2.0]))


def test_weighted_sampling_distribution_all_methods() -> None:
    d = _dist()

    assert d.effective_sample_size() == pytest.approx(2.0)
    assert d.mean() == pytest.approx((1.0 + 2.0 + 4.0) / 4.0)
    assert d.variance(ddof=1) >= 0
    assert d.moded() == 2.0
    assert d.median() == 2.0

    mean_ci = d.mean_confidence_interval(0.95)
    var_ci = d.variance_confidence_interval(0.95)
    assert mean_ci[0] <= mean_ci[1]
    assert var_ci[0] <= var_ci[1]


def test_weighted_sampling_distribution_error_paths() -> None:
    with pytest.raises(TypeError):
        WeightedSamplingDistribution(samples=np.array([1.0]), weights=np.array([1.0]))  # type: ignore[abstract]

    with pytest.raises(ValueError, match="cannot be empty"):
        TestableWeightedSamplingDistribution(samples=np.array([]), weights=np.array([]))

    with pytest.raises(ValueError, match="same shape"):
        TestableWeightedSamplingDistribution(samples=np.array([1.0]), weights=np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="non-negative"):
        TestableWeightedSamplingDistribution(samples=np.array([1.0]), weights=np.array([-1.0]))

    with pytest.raises(ValueError, match="sum of weights"):
        TestableWeightedSamplingDistribution(samples=np.array([1.0]), weights=np.array([0.0]))

    with pytest.raises(ValueError, match="individual_sample_weight"):
        TestableWeightedSamplingDistribution(
            samples=np.array([1.0]), weights=np.array([1.0]), individual_sample_weight=0.0
        )

    d = _dist()
    with pytest.raises(ValueError, match="ddof"):
        d.variance(ddof=-1)
    with pytest.raises(ValueError, match="effective sample size"):
        d.variance(ddof=5)


def test_weighted_sampling_distribution_confidence_edge_case_neff_le_one() -> None:
    d = TestableWeightedSamplingDistribution(
        samples=np.array([1.0, 2.0]),
        weights=np.array([1.0, 1.0]),
        individual_sample_weight=2.0,
    )
    assert d.effective_sample_size() == 1.0
    assert d.mean_confidence_interval() == (-np.inf, np.inf)
    assert d.variance_confidence_interval() == (0.0, np.inf)
