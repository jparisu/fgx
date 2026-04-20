"""Gaussian probability distribution."""

from __future__ import annotations

from math import exp, pi, sqrt
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class GaussianDistribution(Distribution):
    """Gaussian distribution parameterized by mean and variance."""

    def __init__(self, mean: float, variance: float) -> None:
        if not np.isfinite(mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(variance) or variance <= 0.0:
            raise ValueError("variance must be a positive finite value")

        self._mean = float(mean)
        self._variance = float(variance)

    @classmethod
    def from_samples(cls, data: ndarray) -> GaussianDistribution:
        """Estimate Gaussian parameters from univariate empirical samples."""
        samples = cls._coerce_univariate_samples(data)
        return cls(mean=float(np.mean(samples)), variance=float(np.var(samples)))

    def mean(self) -> ndarray:
        return self._statistic(self._mean)

    def variance(self) -> ndarray:
        return self._statistic(self._variance)

    def median(self) -> ndarray:
        return self._statistic(self._mean)

    def mode(self) -> ndarray:
        return self._statistic(self._mean)

    def percentiles(self, percentiles: list[float]) -> ndarray:
        probabilities = self._coerce_percentiles(percentiles)
        distribution = NormalDist(mu=self._mean, sigma=sqrt(self._variance))
        values = [
            float("-inf")
            if probability == 0.0
            else float("inf")
            if probability == 1.0
            else distribution.inv_cdf(float(probability))
            for probability in probabilities
        ]
        return np.asarray(values, dtype=float)

    def pdf(self, x: ndarray) -> float:
        value = self._coerce_univariate_point(x)
        delta = value - self._mean
        return exp(-(delta**2) / (2.0 * self._variance)) / sqrt(2.0 * pi * self._variance)

    def cdf(self, x: ndarray) -> float:
        value = self._coerce_univariate_point(x)
        return float(NormalDist(mu=self._mean, sigma=sqrt(self._variance)).cdf(value))

    def sample(self, n: int, rng: RandomGenerator) -> ndarray:
        """Draw ``n`` samples as an ``(n, 1)`` array using ``rng.gaussian``."""
        if not isinstance(rng, RandomGenerator):
            raise TypeError("rng must be a RandomGenerator instance")
        if n < 0:
            raise ValueError("n must be non-negative")

        return self._samples(rng.gaussian(self._mean, sqrt(self._variance), n=n))

    def max_pdf(self) -> float:
        return 1.0 / sqrt(2.0 * pi * self._variance)
