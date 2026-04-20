"""Uniform probability distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class UniformDistribution(Distribution):
    """Continuous uniform distribution over a closed interval."""

    def __init__(self, lower: float, upper: float) -> None:
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("bounds must be finite")
        if lower >= upper:
            raise ValueError("lower must be strictly smaller than upper")

        self._lower = float(lower)
        self._upper = float(upper)

    @classmethod
    def from_samples(cls, data: ndarray) -> UniformDistribution:
        """Estimate uniform bounds from univariate empirical samples."""
        samples = cls._coerce_univariate_samples(data)
        return cls(lower=float(np.min(samples)), upper=float(np.max(samples)))

    def mean(self) -> ndarray:
        return self._statistic((self._lower + self._upper) / 2.0)

    def variance(self) -> ndarray:
        return self._statistic(((self._upper - self._lower) ** 2) / 12.0)

    def median(self) -> ndarray:
        return self._statistic((self._lower + self._upper) / 2.0)

    def mode(self) -> ndarray:
        return self._statistic((self._lower + self._upper) / 2.0)

    def percentiles(self, percentiles: list[float]) -> ndarray:
        probabilities = self._coerce_percentiles(percentiles)
        return self._lower + probabilities * (self._upper - self._lower)

    def pdf(self, x: ndarray) -> float:
        value = self._coerce_univariate_point(x)
        if self._lower <= value <= self._upper:
            return self.max_pdf()
        return 0.0

    def cdf(self, x: ndarray) -> float:
        value = self._coerce_univariate_point(x)
        if value <= self._lower:
            return 0.0
        if value >= self._upper:
            return 1.0
        return (value - self._lower) / (self._upper - self._lower)

    def sample(self, n: int, rng: RandomGenerator) -> ndarray:
        """Draw ``n`` samples as an ``(n, 1)`` array using ``rng.uniform``."""
        if not isinstance(rng, RandomGenerator):
            raise TypeError("rng must be a RandomGenerator instance")
        if n < 0:
            raise ValueError("n must be non-negative")

        return self._samples(rng.uniform(self._lower, self._upper, n=n))

    def max_pdf(self) -> float:
        return 1.0 / (self._upper - self._lower)
