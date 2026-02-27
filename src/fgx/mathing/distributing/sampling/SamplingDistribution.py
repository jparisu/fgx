"""Sampling-based distribution interfaces."""

from __future__ import annotations

from abc import abstractmethod

from fgx.mathing.distributing.Distribution import Distribution


class SamplingDistribution(Distribution):
    """
    Base class for distributions estimated from sample sets.

    In addition to the common distribution interface, this class defines
    confidence-interval operations for estimators derived from observed data.
    """

    @abstractmethod
    def mean_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """
        Return confidence interval for the mean.

        Args:
            confidence_level (float): Confidence mass in ``(0, 1)``; for example
                ``0.95`` for a 95% interval.

        Returns:
            tuple[float, float]: Lower and upper bounds of the interval.
        """

    @abstractmethod
    def variance_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """
        Return confidence interval for the variance.

        Args:
            confidence_level (float): Confidence mass in ``(0, 1)``; for example
                ``0.95`` for a 95% interval.

        Returns:
            tuple[float, float]: Lower and upper bounds of the variance interval.
        """
