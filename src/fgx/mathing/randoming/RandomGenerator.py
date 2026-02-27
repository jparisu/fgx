"""
Lightweight wrapper around Python's `random.Random` with a stable seeding API.
"""

from __future__ import annotations

import random
from collections.abc import MutableSequence, Sequence
from typing import TypeVar

T = TypeVar("T")


class RandomGenerator:
    """
    A simple wrapper around :class:`random.Random` that provides a few
    convenience methods and stable seed (re)initialization.

    The instance keeps track of the *initial* seed used at construction so you
    can return to it later via :meth:`reset_seed`.
    """

    def __init__(self, seed: int | None = None) -> None:
        """
        Initialize the random number generator.

        Args:
            seed: Seed for the RNG. If ``None``, a seed is sampled uniformly
                from ``[0, 2**32 - 1]`` using :func:`random.randint`.

        Notes:
            The actual seed used is stored and becomes the target of
            :meth:`reset_seed`.
        """
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        self._initial_seed = seed
        self._seed = seed
        self._rng = random.Random(seed)

    def rand(self) -> float:
        """
        Generate a random float in the half-open interval ``[0.0, 1.0)``.

        Returns:
            A float sampled uniformly from ``[0.0, 1.0)``.
        """
        return self._rng.random()

    def randint(self, low: int, high: int) -> int:
        """
        Generate an integer ``N`` such that ``low <= N < high``.

        This is equivalent to :meth:`random.Random.randrange` with ``start=low``
        and ``stop=high``.

        Args:
            low: Lower bound (inclusive).
            high: Upper bound (exclusive).

        Returns:
            An integer in ``[low, high)``.

        Raises:
            ValueError: If ``low >= high``.
        """
        return self._rng.randrange(low, high)

    def choices(
        self, seq: Sequence[T], weights: Sequence[float] | None = None, k: int = 1, replace: bool = True
    ) -> Sequence[T]:
        """
        Choose ``k`` elements from ``seq``, with optional weighting.

        Args:
            seq: A sequence to choose from.
            weights: Optional weights for each element in ``seq``. If provided,
                must be the same length as ``seq``.
            k: Number of elements to choose.
            replace: Whether to sample with replacement.

        Returns:
            A sequence of ``k`` elements chosen from ``seq``.
        """
        if replace:
            return self._rng.choices(seq, weights=weights, k=k)
        else:
            indexes = self._rng.sample(range(len(seq)), k)
            return [seq[i] for i in indexes]

    def choice(self, seq: Sequence[T], weights: Sequence[float] | None = None) -> T:
        """
        Choose a single element from ``seq``, with optional weighting.

        Args:
            seq: A sequence to choose from.
            weights: Optional weights for each element in ``seq``. If provided,
                must be the same length as ``seq``.

        Returns:
            A single element chosen from ``seq``.
        """
        return self.choices(seq, weights=weights, k=1)[0]

    def set_seed(self, seed: int) -> None:
        """
        Set the RNG seed.

        Args:
            seed: New seed for the random number generator.
        """
        self._seed = seed
        self._rng = random.Random(seed)

    def reset_seed(self) -> None:
        """
        Reset the RNG to the seed used at initialization.
        """
        self.set_seed(self._initial_seed)

    def shuffle(self, seq: MutableSequence[T]) -> None:
        """
        Shuffle a mutable sequence *in place*.

        Args:
            seq: A mutable sequence (e.g., a ``list``) to be shuffled.

        Returns:
            None. The input sequence is modified in place.
        """
        self._rng.shuffle(seq)

    def integers(self, low: int, high: int, n: int = 1) -> list[int]:
        """
        Generate samples of random integers in the range ``[low, high)``.

        Args:
            low: Lower bound (inclusive).
            high: Upper bound (exclusive).
            n: Number of samples to generate.

        Returns:
            A list of ``n`` integers drawn uniformly from ``[low, high)``.
        """
        return [self._rng.randint(low, high - 1) for _ in range(n)]

    def gauss(self, mean: float = 0, std: float = 1, n: int = 1) -> list[float]:
        """
        Generate samples from a normal (Gaussian) distribution.

        Args:
            mean: Mean of the normal distribution.
            std: Standard deviation of the normal distribution.
            n: Number of samples to generate.

        Returns:
            A list of ``n`` samples drawn from the specified normal distribution.
        """
        return [self._rng.gauss(mean, std) for _ in range(n)]

    def uniform(self, low: float, high: float, n: int = 1) -> list[float]:
        """
        Generate samples from a uniform distribution over ``[a, b)``.

        Args:
            low: Lower bound of the uniform distribution (inclusive).
            high: Upper bound of the uniform distribution (exclusive).
            n: Number of samples to generate.

        Returns:
            A list of ``n`` samples drawn from the specified uniform distribution.
        """
        return [self._rng.uniform(low, high) for _ in range(n)]

    def exponential(self, scale: float, n: int = 1) -> list[float]:
        """
        Generate samples from an exponential distribution.

        Args:
            scale: The scale parameter (inverse of rate) of the exponential distribution.
            n: Number of samples to generate.

        Returns:
            A list of ``n`` samples drawn from the specified exponential distribution.
        """
        return [self._rng.expovariate(1 / scale) for _ in range(n)]

    def from_pdf(self, pdf: Sequence[float], n: int = 1) -> list[int]:
        """
        Generate samples from a discrete probability distribution defined by ``pdf``.

        Args:
            pdf: A sequence of non-negative numbers representing the probability
                distribution function. The values do not need to sum to 1; they
                will be normalized internally.
            n: Number of samples to generate.

        Returns:
            A list of ``n`` indices sampled according to the provided PDF.
        """
        total = sum(pdf)
        if total == 0:
            raise ValueError("PDF cannot be all zeros.")
        normalized_weights = [p / total for p in pdf]
        return list(self.choices(seq=list(range(len(pdf))), weights=normalized_weights, k=n))

    ######################################
    # METHOD ALIASES

    random = rand
