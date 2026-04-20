"""Locality primitives for comparing pairs of points in a shared space.

The module exposes the abstract :class:`Locality` contract together with two
simple concrete implementations:

- :class:`UniformLocality`, which returns the same locality for every pair.
- :class:`DeltaLocality`, which returns ``1.0`` when points are equal within a
  tolerance and ``0.0`` otherwise.
"""

from fgx.mathing.localiting.DeltaLocality import DeltaLocality
from fgx.mathing.localiting.Locality import Locality
from fgx.mathing.localiting.UniformLocality import UniformLocality

__all__ = ["DeltaLocality", "Locality", "UniformLocality"]
