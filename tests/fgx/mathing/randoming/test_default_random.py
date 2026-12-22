from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from fgx.mathing.randoming import RandomGenerator, get_default_rng, resolve_rng, set_seed


@pytest.fixture(autouse=True)
def _restore_default_seed() -> Iterator[None]:
    """Leave the library-wide default generator as it is at import time."""
    yield
    set_seed(42)


# ---------------------------------------------------------------------------
# set_seed
# ---------------------------------------------------------------------------


def test_set_seed_resets_the_default_sequence() -> None:
    set_seed(5)
    first = get_default_rng().rand(4)
    set_seed(5)

    assert np.array_equal(get_default_rng().rand(4), first)


def test_set_seed_matches_a_fresh_generator_with_that_seed() -> None:
    set_seed(77)

    assert np.array_equal(
        get_default_rng().gaussian(0.0, 1.0, 3), RandomGenerator(77).gaussian(0.0, 1.0, 3)
    )


def test_set_seed_none_draws_a_readable_seed() -> None:
    set_seed(None)
    seed = get_default_rng().seed
    first = get_default_rng().rand(3)

    assert np.array_equal(first, RandomGenerator(seed).rand(3))


def test_set_seed_reseeds_in_place_for_existing_holders() -> None:
    holder = get_default_rng()
    set_seed(3)

    assert holder is get_default_rng()
    assert holder.seed == 3


def test_set_seed_negative_raises() -> None:
    with pytest.raises(ValueError):
        set_seed(-1)


def test_set_seed_non_integer_raises() -> None:
    with pytest.raises(TypeError):
        set_seed("7")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# get_default_rng
# ---------------------------------------------------------------------------


def test_get_default_rng_returns_a_random_generator() -> None:
    assert isinstance(get_default_rng(), RandomGenerator)


def test_get_default_rng_returns_the_same_instance() -> None:
    assert get_default_rng() is get_default_rng()


def test_get_default_rng_starts_from_seed_42_after_reset() -> None:
    set_seed(42)

    assert get_default_rng().seed == 42
    assert np.array_equal(get_default_rng().rand(2), RandomGenerator(42).rand(2))


def test_get_default_rng_state_advances_between_calls() -> None:
    set_seed(1)
    first = get_default_rng().rand(2)

    assert not np.array_equal(get_default_rng().rand(2), first)


# ---------------------------------------------------------------------------
# resolve_rng
# ---------------------------------------------------------------------------


def test_resolve_rng_none_returns_the_default_generator() -> None:
    assert resolve_rng(None) is get_default_rng()


def test_resolve_rng_int_returns_a_new_seeded_generator() -> None:
    resolved = resolve_rng(9)

    assert isinstance(resolved, RandomGenerator)
    assert resolved is not get_default_rng()
    assert resolved.seed == 9
    assert np.array_equal(resolved.rand(3), RandomGenerator(9).rand(3))


def test_resolve_rng_generator_is_returned_unchanged() -> None:
    rng = RandomGenerator(1)

    assert resolve_rng(rng) is rng


def test_resolve_rng_accepts_numpy_integers_and_zero() -> None:
    assert resolve_rng(np.int32(4)).seed == 4
    assert resolve_rng(0).seed == 0


@pytest.mark.parametrize("value", [1.5, "3", True, np.random.default_rng(0), [1]])
def test_resolve_rng_rejects_other_types(value: object) -> None:
    with pytest.raises(TypeError):
        resolve_rng(value)  # type: ignore[arg-type]


def test_resolve_rng_negative_int_raises() -> None:
    with pytest.raises(ValueError):
        resolve_rng(-4)
