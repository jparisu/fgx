"""The library-wide default random generator, shared by the whole process."""

from __future__ import annotations

from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.utilizing.structuring.GenericSingleton import GenericSingleton


class DefaultRandomGenerator(RandomGenerator, GenericSingleton):
    """The :class:`RandomGenerator` used wherever no generator is given.

    Every call ``DefaultRandomGenerator()`` returns the same generator (see
    :class:`~fgx.utilizing.structuring.GenericSingleton.GenericSingleton`),
    seeded with ``42`` when it is first built. Public APIs that take
    ``rng=None`` use it through :func:`~fgx.mathing.randoming.resolve_rng`,
    and :func:`~fgx.mathing.randoming.set_seed` re-seeds it in place, so one
    ``set_seed`` call makes every such API reproducible.

    Note:
        It is shared process state. Code that runs in several threads should
        pass its own :class:`RandomGenerator` instead.

    Examples:
        >>> DefaultRandomGenerator() is DefaultRandomGenerator()
        True
    """
