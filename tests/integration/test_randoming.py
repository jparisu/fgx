from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing import GaussianDistribution
from fgx.mathing.randoming import RandomGenerator, get_default_rng, resolve_rng, set_seed


@pytest.fixture(autouse=True)
def _restore_default_seed() -> Iterator[None]:
    """Leave the library-wide default generator as it is at import time."""
    yield
    set_seed(42)


def test_random_generator_is_importable_from_public_module() -> None:
    assert RandomGenerator.__name__ == "RandomGenerator"
    assert callable(set_seed)
    assert callable(get_default_rng)
    assert callable(resolve_rng)


def _workflow(rng: RandomGenerator) -> list[object]:
    return [
        rng.rand(3).tolist(),
        rng.randint(0, 100),
        rng.integers(0, 5, size=4).tolist(),
        rng.shuffle(list(range(5))).tolist(),
        rng.choose(["x", "y", "z"]),
        rng.gaussian(0.0, 1.0, n=3).tolist(),
        rng.uniform(0.0, 10.0, n=3).tolist(),
        rng.exponential(1.0, n=3).tolist(),
        rng.truncated_normal(0.0, 1.0, -1.0, 1.0, n=3).tolist(),
        rng.derive_seed(),
    ]


def test_seeded_workflow_is_fully_reproducible() -> None:
    assert _workflow(RandomGenerator(seed=42)) == _workflow(RandomGenerator(seed=42))
    assert _workflow(RandomGenerator(seed=1)) != _workflow(RandomGenerator(seed=2))


def test_reset_within_workflow_restores_reproducibility() -> None:
    rng = RandomGenerator(seed=10)
    first = rng.rand(5)
    rng.gaussian(0.0, 1.0, n=100)
    rng.shuffle(list(range(50)))
    rng.reset()

    assert np.array_equal(rng.rand(5), first)


def test_choice_and_shuffle_together_cover_all_options() -> None:
    rng = RandomGenerator(seed=0)
    options = list(range(20))
    sampled = rng.choice(options, values=20, replace=False)

    assert sorted(sampled.tolist()) == options


def test_multiple_distributions_from_same_instance_remain_independent() -> None:
    rng = RandomGenerator(seed=0)
    gauss = rng.gaussian(0.0, 1.0, n=100)
    uniform = rng.uniform(0.0, 1.0, n=100)
    exp = rng.exponential(1.0, n=100)

    assert not np.array_equal(gauss, uniform)
    assert not np.array_equal(gauss, exp)
    assert not np.array_equal(uniform, exp)


def test_set_seed_makes_default_distribution_sampling_reproducible() -> None:
    distribution = GaussianDistribution(mean=0.0, variance=1.0)
    set_seed(123)
    first = distribution.sample(5)
    set_seed(123)

    assert np.array_equal(distribution.sample(5), first)


def test_int_rng_and_generator_rng_give_the_same_samples() -> None:
    distribution = GaussianDistribution(mean=1.0, variance=4.0)

    assert np.array_equal(distribution.sample(6, 31), distribution.sample(6, RandomGenerator(31)))


def test_derived_seed_drives_sklearn_reproducibly() -> None:
    from sklearn.utils import check_random_state

    first = check_random_state(RandomGenerator(5).derive_seed()).rand(3)
    second = check_random_state(RandomGenerator(5).derive_seed()).rand(3)

    assert np.array_equal(first, second)
