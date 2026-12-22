"""Reproducible random number generation for use across :mod:`fgx`.

The module exposes:

- :class:`RandomGenerator`: seeded wrapper around
  ``numpy.random.Generator(PCG64(seed))`` with array outputs.
- :class:`DefaultRandomGenerator`: the library-wide default generator, one
  shared :class:`RandomGenerator`.
- :func:`set_seed`: re-seed the library-wide default generator.
- :func:`get_default_rng`: return the library-wide default generator.
- :func:`resolve_rng`: turn an ``rng: RandomGenerator | int | None`` argument
  into a :class:`RandomGenerator` (``None`` -> default, ``int`` -> new seeded
  generator).
"""

from fgx.mathing.randoming.default_random import get_default_rng, resolve_rng, set_seed
from fgx.mathing.randoming.DefaultRandomGenerator import DefaultRandomGenerator
from fgx.mathing.randoming.RandomGenerator import RandomGenerator

__all__ = [
    "DefaultRandomGenerator",
    "RandomGenerator",
    "get_default_rng",
    "resolve_rng",
    "set_seed",
]
