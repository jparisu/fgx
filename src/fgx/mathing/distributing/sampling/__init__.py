"""Empirical distributions defined by observed samples.

The package provides two estimation families together with weighted variants:

- :class:`HistogramDistribution`
- :class:`WeightedHistogramDistribution`
- :class:`KDEDistribution`
- :class:`WeightedKDEDistribution`
"""

from fgx.mathing.distributing.sampling.HistogramDistribution import HistogramDistribution
from fgx.mathing.distributing.sampling.KDEDistribution import KDEDistribution
from fgx.mathing.distributing.sampling.WeightedHistogramDistribution import (
    WeightedHistogramDistribution,
)
from fgx.mathing.distributing.sampling.WeightedKDEDistribution import WeightedKDEDistribution

__all__ = [
    "HistogramDistribution",
    "KDEDistribution",
    "WeightedHistogramDistribution",
    "WeightedKDEDistribution",
]
