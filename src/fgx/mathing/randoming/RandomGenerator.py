"""Seeded random generator utilities for deterministic workflows.

This module provides a small wrapper around :class:`random.Random` so each
consumer can keep isolated generator state without relying on the shared
module-level generator.
"""

# pylint: disable=invalid-name

from __future__ import annotations

import random
import secrets
from collections.abc import Sequence
from typing import ClassVar, TypeVar

RandomSeed = int | float | str | bytes | bytearray
DEFAULT_SEED = 0
ItemT = TypeVar("ItemT")


class RandomGenerator:
    """Wrap a dedicated random generator to keep reproducible local state.

    Args:
        seed: Seed used to initialize the generator. When omitted, a default
            deterministic seed is used. When `None`, a non-deterministic seed
            is generated.

    Attributes:
        DEFAULT_SEED: Default deterministic seed used when no seed is passed.
    """

    DEFAULT_SEED: ClassVar[int] = DEFAULT_SEED

    def __init__(self, seed: RandomSeed | None = DEFAULT_SEED) -> None:
        """Initialize the generator wrapper.

        Args:
            seed: Seed used to initialize the internal generator.
        """
        self._generator = random.Random()
        self._seed: RandomSeed = self.DEFAULT_SEED
        self.set_seed(seed)

    @property
    def seed(self) -> RandomSeed:
        """Return the current effective seed.

        Returns:
            The seed currently used to reset or reproduce the generator state.
        """
        return self._seed

    @staticmethod
    def pure_random() -> int:
        """Return a non-deterministic seed value.

        Returns:
            A seed derived from system entropy.
        """
        return secrets.randbits(128)

    def set_seed(self, seed: RandomSeed | None = DEFAULT_SEED) -> RandomSeed:
        """Set the effective seed and reset the internal generator state.

        Args:
            seed: Seed used to initialize the internal generator. When `None`,
                a fresh entropy-backed seed is generated first.

        Returns:
            The effective seed currently stored by the generator.
        """
        effective_seed = type(self).pure_random() if seed is None else seed
        self._seed = effective_seed
        self._generator.seed(effective_seed)
        return self._seed

    def reset_seed(self) -> RandomSeed:
        """Reset the internal generator to the current effective seed.

        Returns:
            The seed used to reset the generator.
        """
        self._generator.seed(self._seed)
        return self._seed

    def random(self) -> float:
        """Return the next float in the half-open range [0.0, 1.0).

        Returns:
            A pseudo-random float produced by the internal generator.
        """
        return self._generator.random()

    def rand(self) -> float:
        """Alias for :meth:`random`.

        Returns:
            A pseudo-random float produced by the internal generator.
        """
        return self.random()

    def randint(self, a: int, b: int) -> int:
        """Return a random integer N such that `a <= N <= b`.

        Args:
            a: Inclusive lower bound.
            b: Inclusive upper bound.

        Returns:
            A pseudo-random integer within the requested range.
        """
        return self._generator.randint(a, b)

    def gaussian(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Return a Gaussian-distributed value.

        Args:
            mu: Mean of the Gaussian distribution.
            sigma: Standard deviation of the Gaussian distribution.

        Returns:
            A pseudo-random Gaussian-distributed value.
        """
        return self._generator.gauss(mu, sigma)

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Alias for :meth:`gaussian`.

        Args:
            mu: Mean of the Gaussian distribution.
            sigma: Standard deviation of the Gaussian distribution.

        Returns:
            A pseudo-random Gaussian-distributed value.
        """
        return self.gaussian(mu=mu, sigma=sigma)

    def uniform(self, a: float = 0.0, b: float = 1.0) -> float:
        """Return a uniformly distributed float in the interval [a, b].

        Args:
            a: Lower bound of the interval.
            b: Upper bound of the interval.

        Returns:
            A pseudo-random uniformly distributed float.
        """
        return self._generator.uniform(a, b)

    def exponential(self, lambd: float = 1.0) -> float:
        """Return an exponentially distributed value.

        Args:
            lambd: Rate parameter of the exponential distribution.

        Returns:
            A pseudo-random exponentially distributed value.
        """
        return self._generator.expovariate(lambd)

    def choose(self, sequence: Sequence[ItemT]) -> ItemT:
        """Return one item chosen from a non-empty sequence.

        Args:
            sequence: Candidate items to choose from.

        Returns:
            One selected item from the sequence.
        """
        return self._generator.choice(sequence)

    def choices(
        self,
        population: Sequence[ItemT],
        weights: Sequence[float] | None = None,
        k: int = 1,
    ) -> list[ItemT]:
        """Return `k` items chosen with replacement from the population.

        Args:
            population: Candidate items to sample from.
            weights: Relative selection weights for each population item.
            k: Number of selections to return.

        Returns:
            A list of selected items produced with replacement.
        """
        return self._generator.choices(population, weights=weights, k=k)
