"""Sampling-based distribution interfaces."""

from __future__ import annotations

from abc import abstractmethod

from fgx.mathing.distributing.Distribution import Distribution


class SamplingDistribution(Distribution):
    """Base class for distributions estimated from sample sets."""

    @abstractmethod
    def mean_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """Return confidence interval for the mean."""

    @abstractmethod
    def variance_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """Return confidence interval for the variance."""
