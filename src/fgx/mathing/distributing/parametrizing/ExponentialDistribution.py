"""Exponential distribution."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.distributing.parametrizing.ParametricDistribution import ParametricDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class ExponentialDistribution(ParametricDistribution):
    """Represent a one-dimensional exponential distribution."""

    def __init__(self, rate: float = 1.0) -> None:
        """Store and validate the exponential distribution rate parameter."""
        if rate <= 0.0:
            raise ValueError("ExponentialDistribution requires a strictly positive rate.")
        self._rate = rate

    def mean(self) -> float:
        """Return the mean of the exponential distribution."""
        return 1.0 / self._rate

    def variance(self) -> float:
        """Return the variance of the exponential distribution."""
        return 1.0 / (self._rate * self._rate)

    def pdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the density of the exponential distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        densities = np.where(
            value_array < 0.0,
            0.0,
            self._rate * np.exp(-self._rate * value_array),
        )
        return Distribution.normalize_output(densities)

    def cdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the cumulative probability of the exponential distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        probabilities = np.where(
            value_array < 0.0,
            0.0,
            1.0 - np.exp(-self._rate * value_array),
        )
        return Distribution.normalize_output(probabilities)

    def _percentiles(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the percentiles of the exponential distribution."""
        percentiles = np.empty_like(probabilities)
        finite_mask = probabilities < 1.0
        percentiles[finite_mask] = -np.log1p(-probabilities[finite_mask]) / self._rate
        percentiles[~finite_mask] = math.inf
        return percentiles

    def max_pdf(self) -> float:
        """Return the maximum density of the exponential distribution."""
        return self._rate

    def sample(
        self,
        size: int = 1,
        generator: RandomGenerator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return samples from the exponential distribution."""
        if size <= 0:
            raise ValueError("ExponentialDistribution requires a strictly positive size.")
        resolved_generator = RandomGenerator() if generator is None else generator
        samples = np.array([resolved_generator.exponential(self._rate) for _ in range(size)], dtype=float)
        return Distribution.normalize_output(samples)

    def support(self) -> tuple[float, float]:
        """Return the support of the exponential distribution."""
        return 0.0, math.inf
