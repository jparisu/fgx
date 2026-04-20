from __future__ import annotations

import pytest

from fgx.mathing.randoming import RandomGenerator


def test_random_generator_is_importable_from_public_module() -> None:
    assert RandomGenerator.__name__ == "RandomGenerator"


def test_seeded_workflow_is_fully_reproducible() -> None:
    def run(seed: int) -> list:
        rng = RandomGenerator(seed=seed)
        return [
            rng.rand(3),
            rng.randint(0, 100),
            rng.shuffle(list(range(5))),
            rng.choose(["x", "y", "z"]),
            rng.gaussian(0.0, 1.0, n=3),
            rng.uniform(0.0, 10.0, n=3),
            rng.exponential(1.0, n=3),
        ]

    assert run(42) == run(42)
    assert run(1) != run(2)


def test_reset_within_workflow_restores_reproducibility() -> None:
    rng = RandomGenerator(seed=10)
    first = rng.rand(5)
    rng.gaussian(0.0, 1.0, n=100)
    rng.shuffle(list(range(50)))
    rng.reset()
    assert rng.rand(5) == first


def test_choice_and_shuffle_together_cover_all_options() -> None:
    rng = RandomGenerator(seed=0)
    options = list(range(20))
    sampled = rng.choice(options, values=20, replace=False)
    assert sorted(sampled) == options


def test_multiple_distributions_from_same_instance_remain_independent() -> None:
    rng = RandomGenerator(seed=0)
    gauss = rng.gaussian(0.0, 1.0, n=100)
    uniform = rng.uniform(0.0, 1.0, n=100)
    exp = rng.exponential(1.0, n=100)
    assert gauss != uniform
    assert gauss != exp
    assert uniform != exp
