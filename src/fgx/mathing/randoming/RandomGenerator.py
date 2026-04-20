"""Seeded random number generator for reproducible operations across the library."""

from __future__ import annotations

import random
import secrets
from typing import Any


class RandomGenerator:
    """Reproducible random number generator.

    Every random operation in the library should use a ``RandomGenerator``
    instance to avoid the non-reproducibility that arises when multiple threads
    share a global random state.

    Args:
        seed: Integer seed for the generator.  Defaults to ``42``.  Pass
            ``None`` to generate a seed from a real random source via
            :meth:`real_random`; the generated seed can be retrieved and
            logged for later reproduction.
    """

    def __init__(self, seed: int | None = 42) -> None:
        self._rng = random.Random()
        self.set_seed(seed)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def real_random() -> float:
        """Return a random float in ``[0.0, 1.0)`` from a non-deterministic source.

        Uses :mod:`secrets` (backed by ``os.urandom``) so the value is
        suitable as a cryptographic seed.  Does not use or affect the
        instance's deterministic state.
        """
        return secrets.randbelow(2**53) / (2**53)

    # ------------------------------------------------------------------
    # Seed management
    # ------------------------------------------------------------------

    def set_seed(self, seed: int | None) -> None:
        """Set the seed for the generator.

        Args:
            seed: New integer seed, or ``None`` to draw a seed from
                :meth:`real_random`.
        """
        if seed is None:
            seed = int(self.real_random() * (2**32))
        self._seed = seed
        self._rng.seed(seed)

    def reset(self) -> None:
        """Reset the generator to the state it had after the last :meth:`set_seed` call."""
        self._rng.seed(self._seed)

    # ------------------------------------------------------------------
    # Primitive sampling
    # ------------------------------------------------------------------

    def rand(self, n: int = 1) -> list[float]:
        """Return ``n`` random floats uniformly drawn from ``[0.0, 1.0)``.

        Args:
            n: Number of values to generate.

        Returns:
            List of ``n`` floats.
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        return [self._rng.random() for _ in range(n)]

    def randint(self, a: int, b: int) -> int:
        """Return a random integer ``N`` such that ``a <= N < b``.

        Args:
            a: Lower bound (inclusive).
            b: Upper bound (exclusive).

        Returns:
            A random integer in ``[a, b)``.
        """
        if a >= b:
            raise ValueError(f"a must be less than b, got a={a}, b={b}")
        return self._rng.randrange(a, b)

    # ------------------------------------------------------------------
    # Container operations
    # ------------------------------------------------------------------

    def shuffle(self, items: list[Any]) -> list[Any]:
        """Return a new list with ``items`` in random order.

        The original list is not mutated.

        Args:
            items: Input list to shuffle.

        Returns:
            A new list containing the same elements in a random order.
        """
        copy = list(items)
        self._rng.shuffle(copy)
        return copy

    def choose(self, options: list[Any], weights: list[float] | None = None) -> Any:
        """Return a single random element from ``options``.

        Args:
            options: Non-empty list of candidates.
            weights: Optional list of non-negative weights aligned with
                ``options``.  Defaults to uniform weighting.

        Returns:
            A randomly selected element.
        """
        if not options:
            raise ValueError("options must not be empty")
        return self._rng.choices(options, weights=weights, k=1)[0]

    def choice(
        self,
        options: list[Any],
        values: int,
        weights: list[float] | None = None,
        replace: bool = True,
    ) -> list[Any]:
        """Return a list of ``values`` elements sampled from ``options``.

        Args:
            options: List of candidates to sample from.
            values: Number of elements to return.
            weights: Optional list of non-negative weights aligned with
                ``options``.  Defaults to uniform weighting.
            replace: When ``True`` (default) sampling is with replacement.
                When ``False`` each element can appear at most once; requires
                ``values <= len(options)``.

        Returns:
            List of ``values`` sampled elements.
        """
        if replace:
            return self._rng.choices(options, weights=weights, k=values)
        if values > len(options):
            raise ValueError(
                f"Cannot sample {values} elements without replacement from a "
                f"list of {len(options)} elements"
            )
        if weights is not None:
            # Weighted sampling without replacement via successive draws
            remaining = list(zip(options, weights, strict=False))
            result: list[Any] = []
            for _ in range(values):
                total = sum(w for _, w in remaining)
                r = self._rng.random() * total
                cumulative = 0.0
                for i, (item, w) in enumerate(remaining):
                    cumulative += w
                    if r < cumulative:
                        result.append(item)
                        remaining.pop(i)
                        break
            return result
        return self._rng.sample(options, values)

    # ------------------------------------------------------------------
    # Distribution sampling
    # ------------------------------------------------------------------

    def gaussian(self, mean: float, stddev: float, n: int = 1) -> list[float]:
        """Return ``n`` floats drawn from a Gaussian distribution.

        Args:
            mean: Mean of the distribution.
            stddev: Standard deviation of the distribution.
            n: Number of values to generate.

        Returns:
            List of ``n`` floats.
        """
        if stddev <= 0.0:
            raise ValueError(f"stddev must be positive, got {stddev}")
        return [self._rng.gauss(mean, stddev) for _ in range(n)]

    def uniform(self, a: float, b: float, n: int = 1) -> list[float]:
        """Return ``n`` floats drawn uniformly from ``[a, b]``.

        Args:
            a: Lower bound (inclusive).
            b: Upper bound (inclusive).
            n: Number of values to generate.

        Returns:
            List of ``n`` floats.
        """
        if a > b:
            raise ValueError(f"a must be <= b, got a={a}, b={b}")
        return [self._rng.uniform(a, b) for _ in range(n)]

    def exponential(self, rate: float, n: int = 1) -> list[float]:
        """Return ``n`` floats drawn from an Exponential distribution.

        Args:
            rate: Rate parameter (lambda) of the distribution.  Must be
                positive.
            n: Number of values to generate.

        Returns:
            List of ``n`` floats.
        """
        if rate <= 0.0:
            raise ValueError(f"rate must be positive, got {rate}")
        return [self._rng.expovariate(rate) for _ in range(n)]

    # ------------------------------------------------------------------
    # Aliases
    # ------------------------------------------------------------------

    def random(self, n: int = 1) -> list[float]:
        """Alias for :meth:`rand`."""
        return self.rand(n)

    def normal(self, mean: float, stddev: float, n: int = 1) -> list[float]:
        """Alias for :meth:`gaussian`."""
        return self.gaussian(mean, stddev, n)

    def sample(self, options: list[Any], weights: list[float] | None = None) -> Any:
        """Return a single element sampled without replacement.

        Alias for :meth:`choice` with ``values=1`` and ``replace=False``.
        """
        return self.choice(options, values=1, weights=weights, replace=False)[0]

    def samples(
        self,
        options: list[Any],
        values: int,
        weights: list[float] | None = None,
    ) -> list[Any]:
        """Return multiple elements sampled without replacement.

        Alias for :meth:`choice` with ``replace=False``.
        """
        return self.choice(options, values=values, weights=weights, replace=False)
