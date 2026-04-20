"""Exponential probability distribution."""

from __future__ import annotations

from math import exp, log
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class ExponentialDistribution(Distribution):
    """Exponential distribution parameterized by a positive rate."""

    def __init__(self, rate: float) -> None:
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("rate must be a positive finite value")

        self._rate = float(rate)

    @classmethod
    def from_samples(cls, data: ndarray) -> ExponentialDistribution:
        """Estimate the rate parameter from univariate empirical samples."""
        samples = cls._coerce_univariate_samples(data)
        if np.any(samples < 0.0):
            raise ValueError("exponential samples must be non-negative")
        empirical_mean = float(np.mean(samples))
        if empirical_mean <= 0.0:
            raise ValueError("sample mean must be positive")

        return cls(rate=1.0 / empirical_mean)

    def mean(self) -> ndarray:
        return self._statistic(1.0 / self._rate)

    def variance(self) -> ndarray:
        return self._statistic(1.0 / (self._rate**2))

    def median(self) -> ndarray:
        return self._statistic(log(2.0) / self._rate)

    def mode(self) -> ndarray:
        return self._statistic(0.0)

    def percentiles(self, percentiles: list[float]) -> ndarray:
        probabilities = self._coerce_percentiles(percentiles)
        values = [
            0.0
            if probability == 0.0
            else float("inf")
            if probability == 1.0
            else -log(1.0 - float(probability)) / self._rate
            for probability in probabilities
        ]
        return np.asarray(values, dtype=float)

    def pdf(self, x: ndarray) -> float:
        value = self._coerce_univariate_point(x)
        if value < 0.0:
            return 0.0
        return self._rate * exp(-self._rate * value)

    def cdf(self, x: ndarray) -> float:
        value = self._coerce_univariate_point(x)
        if value < 0.0:
            return 0.0
        return 1.0 - exp(-self._rate * value)

    def sample(self, n: int, rng: RandomGenerator) -> ndarray:
        """Draw ``n`` samples as an ``(n, 1)`` array using ``rng.exponential``."""
        if not isinstance(rng, RandomGenerator):
            raise TypeError("rng must be a RandomGenerator instance")
        if n < 0:
            raise ValueError("n must be non-negative")

        return self._samples(rng.exponential(self._rate, n=n))

    def max_pdf(self) -> float:
        return self._rate
