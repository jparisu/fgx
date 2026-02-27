"""Uniform distribution implementation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class UniformDistribution(Distribution):
    """Continuous uniform distribution on ``[low, high]``."""

    def __init__(self, low: float, high: float) -> None:
        if high <= low:
            raise ValueError("Upper bound 'high' must be greater than lower bound 'low'.")
        self._low = float(low)
        self._high = float(high)

    def mean(self) -> float:
        """Return distribution mean."""
        return 0.5 * (self._low + self._high)

    def variance(self, ddof: int = 0) -> float:
        """Return distribution variance."""
        if ddof != 0:
            raise ValueError("ddof parameter is not applicable for analytical uniform variance.")
        return ((self._high - self._low) ** 2) / 12.0

    def moded(self) -> float:
        """Return one representative mode (midpoint)."""
        return self.mean()

    def median(self) -> float:
        """Return distribution median."""
        return self.mean()

    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate the PDF."""
        x_arr = np.asarray(x, dtype=float)
        inside = (x_arr >= self._low) & (x_arr <= self._high)
        return np.where(inside, 1.0 / (self._high - self._low), 0.0)

    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate the CDF."""
        x_arr = np.asarray(x, dtype=float)
        return np.where(
            x_arr < self._low,
            0.0,
            np.where(x_arr > self._high, 1.0, (x_arr - self._low) / (self._high - self._low)),
        )

    def maximum_pdf(self) -> float:
        """Return the PDF maximum value."""
        return 1.0 / (self._high - self._low)

    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """Draw samples from the uniform distribution."""
        if n < 1:
            raise ValueError("n must be >= 1")
        generator = rng or RandomGenerator()
        return np.asarray(generator.uniform(low=self._low, high=self._high, n=n), dtype=float)
