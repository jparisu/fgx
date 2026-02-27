"""Base interfaces for probability distributions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class Distribution(ABC):
    """Abstract base class for one-dimensional probability distributions."""

    @abstractmethod
    def mean(self) -> float:
        """Return the expected value."""

    @abstractmethod
    def variance(self, ddof: int = 0) -> float:
        """Return the variance."""

    def std(self, ddof: int = 0) -> float:
        """Return the standard deviation."""
        return float(np.sqrt(self.variance(ddof=ddof)))

    @abstractmethod
    def moded(self) -> float:
        """Return the mode."""

    @abstractmethod
    def median(self) -> float:
        """Return the median."""

    @abstractmethod
    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return density values evaluated at ``x``."""

    @abstractmethod
    def maximum_pdf(self) -> float:
        """Return the maximum density value."""

    @abstractmethod
    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return CDF values evaluated at ``x``."""

    @abstractmethod
    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """Draw ``n`` random samples from the distribution."""
