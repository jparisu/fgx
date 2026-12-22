"""Marginal locality primitives based on per-dimension discretization bins.

The :mod:`fgx.mathing.localiting.marginalizing` package exposes
:class:`BinLimits`, which stores reusable equal-width breakpoint arrays, and
:class:`MarginalLocality`, which compares points by assigning each dimension to
bins and combining per-dimension locality values. :func:`integer_values`
detects a feature whose values are a short range of integers, which gets one
bin per integer by default.

Supported behavior controls:
- :class:`DimensionIndependence` chooses how per-dimension localities are
  aggregated (mean or product).
- :class:`Limits` selects how out-of-range coordinates are mapped to bins.
"""

from fgx.mathing.localiting.marginalizing._shared import (
    DimensionIndependence,
    Limits,
)
from fgx.mathing.localiting.marginalizing.BinLimits import BinLimits
from fgx.mathing.localiting.marginalizing.integer_values import (
    MAX_INTEGER_VALUES,
    integer_values,
)
from fgx.mathing.localiting.marginalizing.MarginalLocality import MarginalLocality

__all__ = [
    "MAX_INTEGER_VALUES",
    "BinLimits",
    "DimensionIndependence",
    "Limits",
    "MarginalLocality",
    "integer_values",
]
