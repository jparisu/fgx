from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from fgx.mathing.randoming import (
    DefaultRandomGenerator,
    RandomGenerator,
    get_default_rng,
    resolve_rng,
    set_seed,
)
from fgx.utilizing import GenericSingleton


@pytest.fixture(autouse=True)
def _restore_default_seed() -> Iterator[None]:
    """Leave the library-wide default generator seeded with 42."""
    yield
    set_seed(42)


def test_default_random_generator_is_one_shared_random_generator() -> None:
    generator = DefaultRandomGenerator()

    assert generator is DefaultRandomGenerator()
    assert isinstance(generator, RandomGenerator)
    assert isinstance(generator, GenericSingleton)


def test_default_random_generator_is_the_generator_of_rng_none() -> None:
    assert get_default_rng() is DefaultRandomGenerator()
    assert resolve_rng(None) is DefaultRandomGenerator()


def test_set_seed_reseeds_the_default_random_generator_in_place() -> None:
    holder = DefaultRandomGenerator()

    set_seed(9)

    assert holder.seed == 9
    assert np.array_equal(holder.rand(3), RandomGenerator(9).rand(3))


def test_default_random_generator_is_built_with_seed_42_edge_case() -> None:
    DefaultRandomGenerator.reset_instance()

    generator = DefaultRandomGenerator()

    assert generator.seed == 42
    assert np.array_equal(generator.rand(2), RandomGenerator(42).rand(2))


def test_default_random_generator_rejects_a_seed_argument() -> None:
    with pytest.raises(TypeError, match="takes no arguments"):
        DefaultRandomGenerator(7)  # type: ignore[call-arg]
