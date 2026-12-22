"""Library-wide default random generator and the ``rng`` argument resolver.

Public APIs that need randomness take an argument
``rng: RandomGenerator | int | None = None`` and call :func:`resolve_rng`:

- ``None`` uses the library-wide default generator,
  :class:`~fgx.mathing.randoming.DefaultRandomGenerator.DefaultRandomGenerator`
  (seeded with ``42`` and re-seeded with :func:`set_seed`);
- an ``int`` builds a fresh :class:`RandomGenerator` with that seed;
- a :class:`RandomGenerator` is used as it is.

Calling ``set_seed(seed)`` once at the top of a script therefore makes every
call that relies on the default reproducible.

Note:
    The default generator is shared module state. Code that runs in several
    threads should pass its own :class:`RandomGenerator` instead of relying on
    the default.
"""

from __future__ import annotations

from numbers import Integral

from fgx.mathing.randoming.DefaultRandomGenerator import DefaultRandomGenerator
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def set_seed(seed: int | None) -> None:
    """Re-seed the library-wide default generator in place.

    Every holder of :func:`get_default_rng` sees the new state.

    Args:
        seed: Non-negative integer seed, or ``None`` to draw a fresh seed
            (readable afterwards through ``get_default_rng().seed``).

    Raises:
        TypeError: If ``seed`` is neither ``None`` nor an integer.
        ValueError: If ``seed`` is negative.
    """
    DefaultRandomGenerator().set_seed(seed)


def get_default_rng() -> RandomGenerator:
    """Return the library-wide default generator.

    Returns:
        The shared :class:`DefaultRandomGenerator` used when ``rng=None``.
    """
    return DefaultRandomGenerator()


def resolve_rng(rng: RandomGenerator | int | None) -> RandomGenerator:
    """Return the generator selected by an ``rng`` argument.

    Args:
        rng: ``None`` for the library-wide default generator, an integer seed
            for a new :class:`RandomGenerator`, or a :class:`RandomGenerator`
            to use as it is.

    Returns:
        The resolved :class:`RandomGenerator`.

    Raises:
        TypeError: If ``rng`` is of any other type (including ``bool`` and
            ``numpy.random.Generator``).
        ValueError: If ``rng`` is a negative integer.
    """
    if rng is None:
        return DefaultRandomGenerator()
    if isinstance(rng, RandomGenerator):
        return rng
    if isinstance(rng, Integral) and not isinstance(rng, bool):
        return RandomGenerator(int(rng))
    raise TypeError(
        f"rng must be a RandomGenerator, an integer seed or None, got {type(rng).__name__}"
    )
