"""Normal distribution implementation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.utilizing.decorating.cache import cache_method


class NormalDistribution(Distribution):
    """Normal distribution parameterized by mean and standard deviation."""

    def __init__(self, mean: float, std: float) -> None:
        if std <= 0:
            raise ValueError("Standard deviation must be positive.")
        self._mean = float(mean)
        self._std = float(std)

    def mean(self) -> float:
        """Return distribution mean."""
        return self._mean

    def variance(self, ddof: int = 0) -> float:
        """Return distribution variance."""
        if ddof != 0:
            raise ValueError("ddof parameter is not applicable for analytical normal variance.")
        return self._std**2

    def std(self, ddof: int = 0) -> float:
        """Return distribution standard deviation."""
        if ddof != 0:
            raise ValueError("ddof parameter is not applicable for analytical normal std.")
        return self._std

    def moded(self) -> float:
        """Return distribution mode."""
        return self._mean

    def median(self) -> float:
        """Return distribution median."""
        return self._mean

    @cache_method
    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate the PDF."""
        x_arr = np.asarray(x, dtype=float)
        return norm.pdf(x_arr, loc=self._mean, scale=self._std)

    @cache_method
    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate the CDF."""
        x_arr = np.asarray(x, dtype=float)
        return norm.cdf(x_arr, loc=self._mean, scale=self._std)

    @cache_method
    def maximum_pdf(self) -> float:
        """Return the PDF maximum value."""
        return float(norm.pdf(self._mean, loc=self._mean, scale=self._std))

    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """Draw samples from the normal distribution."""
        if n < 1:
            raise ValueError("n must be >= 1")
        generator = rng or RandomGenerator()
        return np.asarray(generator.gauss(mean=self._mean, std=self._std, n=n), dtype=float)
