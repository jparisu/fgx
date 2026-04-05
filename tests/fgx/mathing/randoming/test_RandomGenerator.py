"""Tests for the RandomGenerator class."""

import random

import pytest

from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_default_seed_produces_reproducible_sequences() -> None:
    """Ensure omitted seeds use the shared deterministic default sequence."""
    left = RandomGenerator()
    right = RandomGenerator()

    assert left.seed == RandomGenerator.DEFAULT_SEED
    assert right.seed == RandomGenerator.DEFAULT_SEED
    assert [left.random() for _ in range(5)] == [right.random() for _ in range(5)]


def test_none_seed_uses_pure_random_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure an explicit None seed resolves through the pure-random seed helper."""

    def _pure_random_seed() -> int:
        return 987654321

    monkeypatch.setattr(RandomGenerator, "pure_random", staticmethod(_pure_random_seed))

    generator = RandomGenerator(seed=None)
    reference = RandomGenerator(seed=987654321)

    assert generator.seed == 987654321
    assert [generator.random() for _ in range(4)] == [reference.random() for _ in range(4)]


def test_reset_seed_replays_the_current_sequence() -> None:
    """Ensure reset_seed restarts the sequence from the stored seed."""
    generator = RandomGenerator(seed=42)

    first_pass = [generator.random() for _ in range(3)]
    _ = generator.random()

    assert generator.reset_seed() == 42
    assert [generator.random() for _ in range(3)] == first_pass


def test_set_seed_switches_to_a_new_deterministic_sequence() -> None:
    """Ensure set_seed updates the stored seed and the generated values."""
    generator = RandomGenerator(seed=1)
    _ = generator.random()

    assert generator.set_seed(7) == 7
    assert generator.seed == 7

    reference = random.Random(7)

    assert generator.random() == reference.random()


def test_aliases_match_their_primary_methods() -> None:
    """Ensure alias methods produce the same values as their primary methods."""
    random_primary = RandomGenerator(seed=11)
    random_alias = RandomGenerator(seed=11)
    gaussian_primary = RandomGenerator(seed=23)
    gaussian_alias = RandomGenerator(seed=23)

    assert random_alias.rand() == random_primary.random()
    assert gaussian_alias.normal(mu=1.5, sigma=0.25) == gaussian_primary.gaussian(mu=1.5, sigma=0.25)


def test_numeric_methods_match_python_random_reference() -> None:
    """Ensure wrapped numeric methods delegate to the dedicated random.Random instance."""
    seed = 101
    generator = RandomGenerator(seed=seed)
    reference = random.Random(seed)

    assert generator.randint(2, 9) == reference.randint(2, 9)
    assert generator.uniform(-1.0, 3.0) == reference.uniform(-1.0, 3.0)
    assert generator.exponential(2.5) == reference.expovariate(2.5)


def test_choose_and_choices_match_python_random_reference() -> None:
    """Ensure sequence selection helpers mirror the wrapped random.Random behavior."""
    seed = 202
    population = ["a", "b", "c", "d"]
    weights = [1.0, 2.0, 3.0, 4.0]
    generator = RandomGenerator(seed=seed)
    reference = random.Random(seed)

    assert generator.choose(population) == reference.choice(population)
    assert generator.choices(population, weights=weights, k=5) == reference.choices(population, weights=weights, k=5)


def test_choose_requires_a_non_empty_sequence() -> None:
    """Ensure choose raises the standard error for an empty sequence."""
    generator = RandomGenerator(seed=3)

    with pytest.raises(IndexError):
        generator.choose([])
