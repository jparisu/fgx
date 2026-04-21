"""Module-level singleton registry mapping colour names to RGBA tuples."""

from __future__ import annotations

from fgx.utilizing.structuring.GenericSingleton import GenericSingleton

_RGBA = tuple[float, float, float, float]

ColorRegistry: GenericSingleton[_RGBA] = GenericSingleton(tuple)

__all__ = ["ColorRegistry"]
