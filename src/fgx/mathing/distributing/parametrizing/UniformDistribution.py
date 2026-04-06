"""Uniform distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.distributing.parametrizing.ParametricDistribution import ParametricDistribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class UniformDistribution(ParametricDistribution):
    """Represent a one-dimensional uniform distribution."""

    def __init__(self, lower: float = 0.0, upper: float = 1.0) -> None:
        """Store and validate the uniform distribution bounds."""
        if upper <= lower:
            raise ValueError("UniformDistribution requires upper to be strictly greater than lower.")
        self._lower = lower
        self._upper = upper
        self._width = upper - lower

    def mean(self) -> float:
        """Return the mean of the uniform distribution."""
        return (self._lower + self._upper) / 2.0

    def variance(self) -> float:
        """Return the variance of the uniform distribution."""
        return (self._width * self._width) / 12.0

    def pdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the density of the uniform distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        densities = np.where(
            (value_array >= self._lower) & (value_array <= self._upper),
            1.0 / self._width,
            0.0,
        )
        return Distribution.normalize_output(densities)

    def cdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the cumulative probability of the uniform distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        probabilities = np.where(
            value_array <= self._lower,
            0.0,
            np.where(
                value_array >= self._upper,
                1.0,
                (value_array - self._lower) / self._width,
            ),
        )
        return Distribution.normalize_output(probabilities)

    def _percentiles(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the percentiles of the uniform distribution."""
        return self._lower + (probabilities * self._width)

    def max_pdf(self) -> float:
        """Return the maximum density of the uniform distribution."""
        return 1.0 / self._width

    def sample(
        self,
        size: int = 1,
        generator: RandomGenerator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return samples from the uniform distribution."""
        if size <= 0:
            raise ValueError("UniformDistribution requires a strictly positive size.")
        resolved_generator = RandomGenerator() if generator is None else generator
        samples = np.array(
            [resolved_generator.uniform(self._lower, self._upper) for _ in range(size)],
            dtype=float,
        )
        return Distribution.normalize_output(samples)

    def support(self) -> tuple[float, float]:
        """Return the support of the uniform distribution."""
        return self._lower, self._upper
