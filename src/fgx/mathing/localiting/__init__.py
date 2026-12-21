"""Locality primitives for comparing pairs of points in a shared space.

The module exposes the abstract :class:`Locality` contract together with simple
concrete implementations and a shared Silverman helper:

- :class:`UniformLocality`, which returns the same locality for every pair.
- :class:`DeltaLocality`, which returns ``1.0`` when points are equal within a
  tolerance and ``0.0`` otherwise.
- :class:`ProductLocality`, which multiplies localities that each compare one
  block of the point.
- :func:`silverman_bandwidth`, which computes per-dimension Silverman widths
  that align bandwidth- and bin-based locality defaults.
"""

from fgx.mathing.localiting.DeltaLocality import DeltaLocality
from fgx.mathing.localiting.Locality import Locality
from fgx.mathing.localiting.ProductLocality import ProductLocality
from fgx.mathing.localiting.silverman_bandwidth import silverman_bandwidth
from fgx.mathing.localiting.UniformLocality import UniformLocality

__all__ = [
    "DeltaLocality",
    "Locality",
    "ProductLocality",
    "UniformLocality",
    "silverman_bandwidth",
]
