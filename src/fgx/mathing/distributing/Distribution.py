"""Base interfaces for probability distributions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class Distribution(ABC):
    """
    Abstract base class for one-dimensional probability distributions.

    Subclasses implement the analytical or empirical behavior for:
    - Central moments (`mean`, `variance`, `std`)
    - Location statistics (`moded`, `median`)
    - Density and cumulative functions (`pdf`, `cdf`)
    - Random generation (`random_sample`)
    """

    @abstractmethod
    def mean(self) -> float:
        """
        Return the expected value.

        Returns:
            float: Distribution mean.
        """

    @abstractmethod
    def variance(self, ddof: int = 0) -> float:
        """
        Return the variance.

        Args:
            ddof (int): Delta degrees of freedom used by sample-based
                implementations for finite-sample correction.

        Returns:
            float: Distribution variance.
        """

    def std(self, ddof: int = 0) -> float:
        """
        Return the standard deviation.

        Args:
            ddof (int): Delta degrees of freedom forwarded to :meth:`variance`.

        Returns:
            float: Standard deviation ``sqrt(variance(ddof))``.
        """
        return float(np.sqrt(self.variance(ddof=ddof)))

    @abstractmethod
    def moded(self) -> float:
        """
        Return a mode of the distribution.

        Returns:
            float: A value that maximizes the density/mass.
        """

    @abstractmethod
    def median(self) -> float:
        """
        Return the median.

        Returns:
            float: Median value.
        """

    @abstractmethod
    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Return density values evaluated at ``x``.

        Args:
            x (NDArray[np.floating]): Points where the density is evaluated.

        Returns:
            NDArray[np.floating]: Density values aligned with ``x``.
        """

    @abstractmethod
    def maximum_pdf(self) -> float:
        """
        Return the maximum density value.

        Returns:
            float: Maximum value of the PDF/PMF.
        """

    @abstractmethod
    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Return CDF values evaluated at ``x``.

        Args:
            x (NDArray[np.floating]): Points where the cumulative probability is
                evaluated.

        Returns:
            NDArray[np.floating]: CDF values aligned with ``x``.
        """

    @abstractmethod
    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """
        Draw ``n`` random samples from the distribution.

        Args:
            n (int): Number of samples to generate.
            rng (RandomGenerator | None): Optional deterministic random generator.
                If ``None``, implementation may create a local generator.

        Returns:
            NDArray[np.floating]: Sampled values with length ``n``.
        """
