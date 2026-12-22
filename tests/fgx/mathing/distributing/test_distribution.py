from __future__ import annotations

from abc import ABC

import numpy as np
import pytest

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator, resolve_rng


class ConcreteDistribution(Distribution):
    def mean(self) -> np.ndarray:
        return np.array([1.0])

    def variance(self) -> np.ndarray:
        return np.array([2.0])

    def median(self) -> np.ndarray:
        return np.array([1.0])

    def mode(self) -> np.ndarray:
        return np.array([0.0])

    def percentiles(self, percentiles: list[float]) -> np.ndarray:
        return np.asarray(percentiles, dtype=float)

    def pdf(self, x: np.ndarray) -> float:
        value = np.asarray(x, dtype=float).reshape(-1)
        if value.size != 1:
            raise ValueError("expected a single scalar point")
        return float(value[0] + 1.0)

    def cdf(self, x: np.ndarray) -> float:
        value = np.asarray(x, dtype=float).reshape(-1)
        if value.size != 1:
            raise ValueError("expected a single scalar point")
        return float(value[0] + 0.5)

    def sample(self, n: int, rng: RandomGenerator | int | None = None) -> np.ndarray:
        return self._samples(resolve_rng(rng).uniform(0.0, 1.0, n=self._sample_count(n)))

    def max_pdf(self) -> float:
        return 1.0


def test_distribution_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        Distribution()


def test_distribution_is_abstract_base_class() -> None:
    assert issubclass(Distribution, ABC)


def test_pdfs_applies_pdf_to_one_dimensional_batches() -> None:
    distribution = ConcreteDistribution()

    result = distribution.pdfs(np.array([0.0, 1.0, 2.0]))

    assert np.allclose(result, np.array([1.0, 2.0, 3.0]))


def test_cdfs_applies_cdf_to_column_batches() -> None:
    distribution = ConcreteDistribution()

    result = distribution.cdfs(np.array([[0.0], [1.0], [2.0]]))

    assert np.allclose(result, np.array([0.5, 1.5, 2.5]))


def test_pdfs_empty_batch_returns_empty_array() -> None:
    distribution = ConcreteDistribution()

    result = distribution.pdfs(np.array([], dtype=float))

    assert result.shape == (0,)


def test_cdfs_three_dimensional_input_raises() -> None:
    distribution = ConcreteDistribution()

    with pytest.raises(ValueError):
        distribution.cdfs(np.zeros((2, 1, 1)))


def test_sample_helpers_shape_and_validate_counts() -> None:
    distribution = ConcreteDistribution()

    assert distribution.sample(3, 0).shape == (3, 1)
    assert distribution.sample(0).shape == (0, 1)
    with pytest.raises(ValueError):
        distribution.sample(-2)


def test_sample_signature_accepts_positional_generator() -> None:
    distribution = ConcreteDistribution()

    assert np.array_equal(distribution.sample(4, RandomGenerator(1)), distribution.sample(4, 1))
