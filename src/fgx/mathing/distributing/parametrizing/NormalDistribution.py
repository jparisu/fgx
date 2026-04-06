"""Normal distribution."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.distributing.parametrizing.ParametricDistribution import ParametricDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class NormalDistribution(ParametricDistribution):
    """Represent a one-dimensional normal distribution."""

    def __init__(self, mean: float = 0.0, std: float = 1.0) -> None:
        """Store and validate the normal distribution parameters."""
        if std <= 0.0:
            raise ValueError("NormalDistribution requires a strictly positive std.")
        self._mean = mean
        self._std = std
        self._normal = NormalDist(mu=mean, sigma=std)

    def mean(self) -> float:
        """Return the mean of the normal distribution."""
        return self._mean

    def variance(self) -> float:
        """Return the variance of the normal distribution."""
        return self._std * self._std

    def pdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the density of the normal distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        standardized = (value_array - self._mean) / self._std
        densities = np.exp(-0.5 * np.square(standardized)) / (self._std * math.sqrt(2.0 * math.pi))
        return Distribution.normalize_output(densities)

    def cdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the cumulative probability of the normal distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        probabilities = np.array([self._normal.cdf(float(value)) for value in value_array], dtype=float)
        return Distribution.normalize_output(probabilities)

    def _percentiles(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the percentiles of the normal distribution."""
        return np.array([self._normal.inv_cdf(float(probability)) for probability in probabilities], dtype=float)

    def max_pdf(self) -> float:
        """Return the maximum density of the normal distribution."""
        return float(self.pdf(self._mean))

    def sample(
        self,
        size: int = 1,
        generator: RandomGenerator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return samples from the normal distribution."""
        if size <= 0:
            raise ValueError("NormalDistribution requires a strictly positive size.")
        resolved_generator = RandomGenerator() if generator is None else generator
        samples = np.array(
            [resolved_generator.gaussian(mu=self._mean, sigma=self._std) for _ in range(size)],
            dtype=float,
        )
        return Distribution.normalize_output(samples)

    def support(self) -> tuple[float, float]:
        """Return the support of the normal distribution."""
        return -math.inf, math.inf
