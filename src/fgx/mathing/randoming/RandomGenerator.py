"""Seeded random number generator for reproducible operations across the library."""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from math import erf, isfinite, isnan, sqrt
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any

_DERIVED_SEED_UPPER = 2**31 - 1
_MIN_TRUNCATED_MASS = 1e-6
_MAX_BATCH = 2**22


class RandomGenerator:
    """Reproducible random number generator backed by NumPy.

    Every random operation in the library goes through a ``RandomGenerator``
    so results can be reproduced from a single integer seed. The generator
    wraps ``numpy.random.Generator(numpy.random.PCG64(seed))``: two instances
    built with the same seed produce identical sequences, and each instance
    owns its own state (no shared global state between threads).

    Single-value methods (:meth:`randint`, :meth:`choose`, :meth:`sample`)
    return Python scalars or elements. Multi-value methods (:meth:`rand`,
    :meth:`gaussian`, :meth:`uniform`, :meth:`exponential`,
    :meth:`truncated_normal`, :meth:`choice`, :meth:`samples`,
    :meth:`shuffle`, :meth:`permutation`) return NumPy arrays. Libraries that
    need a NumPy generator or an integer ``random_state`` (for example
    scikit-learn) can use :attr:`numpy` or :meth:`derive_seed`.

    Args:
        seed: Non-negative integer seed. Defaults to ``42``. Pass ``None`` to
            draw a fresh seed from :meth:`real_random`; the drawn seed stays
            readable through :attr:`seed` so the run can be reproduced.

    Raises:
        TypeError: If ``seed`` is neither ``None`` nor an integer.
        ValueError: If ``seed`` is negative.

    Examples:
        >>> rng = RandomGenerator(7)
        >>> again = RandomGenerator(7)
        >>> bool(np.array_equal(rng.rand(3), again.rand(3)))
        True
    """

    def __init__(self, seed: int | None = 42) -> None:
        """Initialize the generator (see the class docstring).

        Args:
            seed: Non-negative integer seed, or ``None`` to draw one.

        Raises:
            TypeError: If ``seed`` is neither ``None`` nor an integer.
            ValueError: If ``seed`` is negative.
        """
        self._seed = 0
        self._generator = np.random.Generator(np.random.PCG64(0))
        self.set_seed(seed)

    def __repr__(self) -> str:
        """Return a representation that shows the active seed."""
        return f"RandomGenerator(seed={self._seed})"

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def real_random() -> float:
        """Return a random float in ``[0.0, 1.0)`` from a non-deterministic source.

        Uses :mod:`secrets` (backed by ``os.urandom``) so the value is
        suitable as a cryptographic seed. Does not use or affect the
        instance's deterministic state.

        Returns:
            A float in ``[0.0, 1.0)``.
        """
        return secrets.randbelow(2**53) / (2**53)

    # ------------------------------------------------------------------
    # Seed management
    # ------------------------------------------------------------------

    @property
    def seed(self) -> int:
        """Return the seed of the generator (also when it was drawn from ``None``)."""
        return self._seed

    @property
    def numpy(self) -> np.random.Generator:
        """Return the underlying :class:`numpy.random.Generator`.

        Draws made through the returned generator advance this instance's
        state, so they stay reproducible from :attr:`seed`.
        """
        return self._generator

    def set_seed(self, seed: int | None) -> None:
        """Re-seed the generator.

        Args:
            seed: New non-negative integer seed, or ``None`` to draw a seed
                from :meth:`real_random`.

        Raises:
            TypeError: If ``seed`` is neither ``None`` nor an integer.
            ValueError: If ``seed`` is negative.
        """
        if seed is None:
            resolved = int(self.real_random() * (2**32))
        else:
            if isinstance(seed, bool) or not isinstance(seed, Integral):
                raise TypeError(f"seed must be an integer or None, got {type(seed).__name__}")
            resolved = int(seed)
            if resolved < 0:
                raise ValueError(f"seed must be non-negative, got {resolved}")
        self._seed = resolved
        self._generator = np.random.Generator(np.random.PCG64(resolved))

    def reset(self) -> None:
        """Reset the generator to the state it had after the last :meth:`set_seed` call."""
        self._generator = np.random.Generator(np.random.PCG64(self._seed))

    def derive_seed(self) -> int:
        """Return a reproducible integer seed drawn from this generator.

        Useful for libraries that take an integer ``random_state`` (for
        example scikit-learn estimators). Each call advances the generator.

        Returns:
            An integer in ``[0, 2**31 - 1)``.
        """
        return int(self._generator.integers(0, _DERIVED_SEED_UPPER))

    # ------------------------------------------------------------------
    # Primitive sampling
    # ------------------------------------------------------------------

    def rand(self, n: int = 1) -> ndarray:
        """Return ``n`` random floats uniformly drawn from ``[0.0, 1.0)``.

        Args:
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``n`` is negative.
        """
        count = _validate_count(n)
        return np.asarray(self._generator.random(count), dtype=float)

    def randint(self, a: int, b: int) -> int:
        """Return a random integer ``N`` such that ``a <= N < b``.

        Args:
            a: Lower bound (inclusive).
            b: Upper bound (exclusive).

        Returns:
            A random integer in ``[a, b)``.

        Raises:
            ValueError: If ``a >= b``.
        """
        if a >= b:
            raise ValueError(f"a must be less than b, got a={a}, b={b}")
        return int(self._generator.integers(a, b))

    def integers(self, low: int, high: int, size: int | None = None) -> int | ndarray:
        """Return random integers from ``[low, high)``.

        Args:
            low: Lower bound (inclusive).
            high: Upper bound (exclusive).
            size: Number of values to draw. ``None`` returns a single
                Python ``int``.

        Returns:
            One integer when ``size`` is ``None``, otherwise an integer array
            of shape ``(size,)``.

        Raises:
            ValueError: If ``low >= high`` or ``size`` is negative.
        """
        if low >= high:
            raise ValueError(f"low must be less than high, got low={low}, high={high}")
        if size is None:
            return int(self._generator.integers(low, high))
        count = _validate_count(size, name="size")
        return np.asarray(self._generator.integers(low, high, size=count), dtype=np.int64)

    # ------------------------------------------------------------------
    # Container operations
    # ------------------------------------------------------------------

    def shuffle(self, items: Sequence[Any] | ndarray) -> ndarray:
        """Return a new array with ``items`` in random order.

        The input is not mutated.

        Args:
            items: Sequence or array to shuffle (along its first axis).

        Returns:
            A new array containing the same elements in a random order.
        """
        values = _as_option_array(items)
        return np.asarray(values[self._generator.permutation(values.shape[0])])

    def permutation(self, x: int | Sequence[Any] | ndarray) -> ndarray:
        """Return a random permutation.

        Args:
            x: An integer ``n`` to permute ``arange(n)``, or a sequence/array
                to permute along its first axis (the input is not mutated).

        Returns:
            The permuted array.

        Raises:
            TypeError: If ``x`` is a boolean.
            ValueError: If ``x`` is a negative integer.
        """
        if isinstance(x, bool):
            raise TypeError("x must be an integer, a sequence or an array, not a boolean")
        if isinstance(x, (int, np.integer)):
            count = _validate_count(int(x), name="x")
            return np.asarray(self._generator.permutation(count))
        return self.shuffle(x)

    def choose(
        self, options: Sequence[Any] | ndarray, weights: Sequence[float] | None = None
    ) -> Any:
        """Return a single random element from ``options``.

        Args:
            options: Non-empty sequence of candidates.
            weights: Optional non-negative weights aligned with ``options``.
                Defaults to uniform weighting.

        Returns:
            A randomly selected element (the original object, not a copy).

        Raises:
            ValueError: If ``options`` is empty or ``weights`` are invalid.
        """
        size = len(options)
        if size == 0:
            raise ValueError("options must not be empty")
        probabilities = _probabilities(weights, size)
        index = int(self._generator.choice(size, p=probabilities))
        return options[index]

    def choice(
        self,
        options: Sequence[Any] | ndarray,
        values: int,
        weights: Sequence[float] | None = None,
        replace: bool = True,
    ) -> ndarray:
        """Return ``values`` elements sampled from ``options``.

        Args:
            options: Sequence of candidates to sample from.
            values: Number of elements to return.
            weights: Optional non-negative weights aligned with ``options``.
                Defaults to uniform weighting.
            replace: When ``True`` (default) sampling is with replacement.
                When ``False`` each element can appear at most once, which
                requires ``values`` candidates with a positive weight.

        Returns:
            Array of ``values`` sampled elements.

        Raises:
            ValueError: If ``values`` is negative, ``options`` is empty while
                ``values > 0``, ``weights`` are invalid, or there are not
                enough candidates to sample without replacement.
        """
        count = _validate_count(values, name="values")
        pool = _as_option_array(options)
        size = pool.shape[0]
        if count == 0:
            return pool[:0].copy()
        if size == 0:
            raise ValueError("options must not be empty")
        probabilities = _probabilities(weights, size)
        if not replace:
            available = size if probabilities is None else int(np.count_nonzero(probabilities))
            if count > available:
                raise ValueError(
                    f"Cannot sample {count} elements without replacement from "
                    f"{available} candidate(s) with positive weight"
                )
        indices = self._generator.choice(size, size=count, replace=replace, p=probabilities)
        return np.asarray(pool[indices])

    # ------------------------------------------------------------------
    # Distribution sampling
    # ------------------------------------------------------------------

    def gaussian(self, mean: float, stddev: float, n: int = 1) -> ndarray:
        """Return ``n`` floats drawn from a Gaussian distribution.

        Args:
            mean: Mean of the distribution.
            stddev: Standard deviation of the distribution.
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``stddev`` is not positive or ``n`` is negative.
        """
        if not stddev > 0.0:
            raise ValueError(f"stddev must be positive, got {stddev}")
        count = _validate_count(n)
        return np.asarray(self._generator.normal(mean, stddev, size=count), dtype=float)

    def uniform(self, a: float, b: float, n: int = 1) -> ndarray:
        """Return ``n`` floats drawn uniformly from ``[a, b)``.

        When ``a == b`` every value equals ``a``.

        Args:
            a: Lower bound (inclusive).
            b: Upper bound (exclusive).
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``a > b`` or ``n`` is negative.
        """
        if a > b:
            raise ValueError(f"a must be <= b, got a={a}, b={b}")
        count = _validate_count(n)
        return np.asarray(self._generator.uniform(a, b, size=count), dtype=float)

    def exponential(self, rate: float, n: int = 1) -> ndarray:
        """Return ``n`` floats drawn from an Exponential distribution.

        Args:
            rate: Rate parameter (lambda) of the distribution. Must be
                positive.
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``rate`` is not positive or ``n`` is negative.
        """
        if not rate > 0.0:
            raise ValueError(f"rate must be positive, got {rate}")
        count = _validate_count(n)
        return np.asarray(self._generator.exponential(1.0 / rate, size=count), dtype=float)

    def truncated_normal(
        self,
        mean: float,
        std: float,
        low: float,
        high: float,
        n: int = 1,
    ) -> ndarray:
        """Return ``n`` floats from a Gaussian truncated to ``[low, high]``.

        Values are drawn from ``N(mean, std^2)`` and every draw that falls
        outside ``[low, high]`` is **redrawn** (rejection sampling), never
        clipped, so the result follows the exact truncated distribution.
        Draws are made in vectorized batches.

        Args:
            mean: Mean of the untruncated Gaussian.
            std: Standard deviation of the untruncated Gaussian.
            low: Lower bound (inclusive). May be ``-inf``.
            high: Upper bound (inclusive). May be ``inf``.
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)`` with every value in ``[low, high]``.

        Raises:
            ValueError: If ``mean`` is not finite, ``std`` is not positive and
                finite, ``low >= high``, the interval holds a negligible
                probability mass (below ``1e-6``), or ``n`` is negative.
        """
        if not isfinite(mean):
            raise ValueError("mean must be finite")
        if not (isfinite(std) and std > 0.0):
            raise ValueError(f"std must be positive and finite, got {std}")
        if isnan(low) or isnan(high) or not low < high:
            raise ValueError(f"low must be less than high, got low={low}, high={high}")
        count = _validate_count(n)

        mass = _normal_cdf((high - mean) / std) - _normal_cdf((low - mean) / std)
        if not mass >= _MIN_TRUNCATED_MASS:
            raise ValueError(
                "the truncation interval holds a negligible probability mass; "
                "redraw sampling would not terminate"
            )

        accepted = np.empty(count, dtype=float)
        filled = 0
        while filled < count:
            remaining = count - filled
            batch = min(int(np.ceil(remaining / mass * 1.1)) + 16, _MAX_BATCH)
            draws = self._generator.normal(mean, std, size=batch)
            inside = draws[(draws >= low) & (draws <= high)][:remaining]
            accepted[filled : filled + inside.size] = inside
            filled += inside.size
        return accepted

    # ------------------------------------------------------------------
    # Aliases
    # ------------------------------------------------------------------

    def random(self, n: int = 1) -> ndarray:
        """Alias for :meth:`rand`.

        Args:
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)``.
        """
        return self.rand(n)

    def normal(self, mean: float, stddev: float, n: int = 1) -> ndarray:
        """Alias for :meth:`gaussian`.

        Args:
            mean: Mean of the distribution.
            stddev: Standard deviation of the distribution.
            n: Number of values to generate.

        Returns:
            Float array of shape ``(n,)``.
        """
        return self.gaussian(mean, stddev, n)

    def sample(
        self, options: Sequence[Any] | ndarray, weights: Sequence[float] | None = None
    ) -> Any:
        """Return a single element sampled without replacement.

        Equivalent to :meth:`choose`, kept as an alias of :meth:`choice` with
        ``values=1`` and ``replace=False``.

        Args:
            options: Non-empty sequence of candidates.
            weights: Optional non-negative weights aligned with ``options``.

        Returns:
            A randomly selected element.
        """
        return self.choose(options, weights=weights)

    def samples(
        self,
        options: Sequence[Any] | ndarray,
        values: int,
        weights: Sequence[float] | None = None,
    ) -> ndarray:
        """Return multiple elements sampled without replacement.

        Alias for :meth:`choice` with ``replace=False``.

        Args:
            options: Sequence of candidates to sample from.
            values: Number of elements to return.
            weights: Optional non-negative weights aligned with ``options``.

        Returns:
            Array of ``values`` distinct elements.
        """
        return self.choice(options, values=values, weights=weights, replace=False)


def _validate_count(n: int, *, name: str = "n") -> int:
    """Return ``n`` as a non-negative ``int``."""
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise TypeError(f"{name} must be an integer, got {type(n).__name__}")
    count = int(n)
    if count < 0:
        raise ValueError(f"{name} must be non-negative, got {count}")
    return count


def _as_option_array(options: Sequence[Any] | ndarray) -> np.ndarray:
    """Return ``options`` as an array indexable along its first axis.

    NumPy arrays are used as they are. Other sequences become a
    one-dimensional array: numeric and all-string sequences keep a native
    dtype, anything else (mixed types, tuples, lists, arbitrary objects)
    becomes an object array holding the original elements, so nested items
    are never split into extra dimensions and mixed items are never coerced.
    """
    if isinstance(options, np.ndarray):
        return options
    items = list(options)
    if not items:
        return np.asarray([], dtype=float)
    try:
        candidate: np.ndarray | None = np.asarray(items)
    except (TypeError, ValueError):
        candidate = None
    if candidate is not None and candidate.ndim == 1:
        if candidate.dtype.kind in "biufc":
            return candidate
        if candidate.dtype.kind == "U" and all(isinstance(item, str) for item in items):
            return candidate
    array = np.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        array[index] = item
    return array


def _probabilities(weights: Sequence[float] | None, size: int) -> np.ndarray | None:
    """Return normalized selection probabilities, or ``None`` for uniform weights."""
    if weights is None:
        return None
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or values.size != size:
        raise ValueError("weights must be one-dimensional and aligned with options")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("weights must be finite and non-negative")
    total = float(np.sum(values))
    if not total > 0.0:
        raise ValueError("weights must contain at least one positive value")
    return np.asarray(values / total, dtype=float)


def _normal_cdf(z: float) -> float:
    """Return the standard normal CDF at ``z`` (handles infinities)."""
    if z == float("inf"):
        return 1.0
    if z == float("-inf"):
        return 0.0
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))
