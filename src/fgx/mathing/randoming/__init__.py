"""Reproducible random number generation for use across :mod:`fgx`.

The module exposes a single class:

- :class:`RandomGenerator`: seeded wrapper around the standard library
  ``random`` module that prevents shared global state between threads.
"""

from fgx.mathing.randoming.RandomGenerator import RandomGenerator

__all__ = ["RandomGenerator"]
