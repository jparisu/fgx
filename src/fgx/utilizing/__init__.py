"""General-purpose utility abstractions for :mod:`fgx`."""

from fgx.utilizing.imaging import trim_white_borders
from fgx.utilizing.structuring import GenericRegistry, GenericSingleton

__all__ = ["GenericRegistry", "GenericSingleton", "trim_white_borders"]
