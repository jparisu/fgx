"""Uniform probability distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator, resolve_rng

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class UniformDistribution(Distribution):
    """Continuous uniform distribution over a closed interval."""

    def __init__(self, lower: float, upper: float) -> None:
        """Initialize the distribution.

        Args:
            lower: Finite lower bound.
            upper: Finite upper bound, strictly greater than ``lower``.

        Raises:
            ValueError: If a bound is not finite or ``lower >= upper``.
        """
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("bounds must be finite")
        if lower >= upper:
            raise ValueError("lower must be strictly smaller than upper")

        self._lower = float(lower)
        self._upper = float(upper)

    @classmethod
    def from_samples(cls, data: ndarray) -> UniformDistribution:
        """Estimate uniform bounds from univariate empirical samples.

        The fitted parameters are the sample minimum and maximum.

        Args:
            data: One-dimensional samples or a single-column matrix.

        Returns:
            The fitted distribution.

        Raises:
            ValueError: If the samples are empty, multivariate, non-finite or
                constant.
        """
        samples = cls._coerce_univariate_samples(data)
        return cls(lower=float(np.min(samples)), upper=float(np.max(samples)))

    def mean(self) -> ndarray:
        """Return the mean of the distribution (``(lower + upper) / 2``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic((self._lower + self._upper) / 2.0)

    def variance(self) -> ndarray:
        """Return the variance of the distribution (``(upper - lower)^2 / 12``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(((self._upper - self._lower) ** 2) / 12.0)

    def median(self) -> ndarray:
        """Return the median of the distribution (``(lower + upper) / 2``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic((self._lower + self._upper) / 2.0)

    def mode(self) -> ndarray:
        """Return the midpoint as the mode (every point of the interval is a mode).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic((self._lower + self._upper) / 2.0)

    def percentiles(self, percentiles: list[float]) -> ndarray:
        """Return the quantiles of the distribution at the given probabilities.

        Args:
            percentiles: Probabilities in ``[0, 1]``.

        Returns:
            Array with one quantile per probability.

        Raises:
            ValueError: If a probability is outside ``[0, 1]``.
        """
        probabilities = self._coerce_percentiles(percentiles)
        return np.asarray(self._lower + probabilities * (self._upper - self._lower), dtype=float)

    def pdf(self, x: ndarray) -> float:
        """Return the density at a single point.

        Args:
            x: Scalar point (or a one-element array).

        Returns:
            The density value.

        Raises:
            ValueError: If ``x`` is not a single finite value.
        """
        value = self._coerce_univariate_point(x)
        if self._lower <= value <= self._upper:
            return self.max_pdf()
        return 0.0

    def cdf(self, x: ndarray) -> float:
        """Return the cumulative probability at a single point.

        Args:
            x: Scalar point (or a one-element array).

        Returns:
            The cumulative probability ``P(X <= x)``.

        Raises:
            ValueError: If ``x`` is not a single finite value.
        """
        value = self._coerce_univariate_point(x)
        if value <= self._lower:
            return 0.0
        if value >= self._upper:
            return 1.0
        return (value - self._lower) / (self._upper - self._lower)

    def sample(self, n: int, rng: RandomGenerator | int | None = None) -> ndarray:
        """Draw ``n`` samples as an ``(n, 1)`` array using ``rng.uniform``.

        Args:
            n: Number of samples to draw (non-negative).
            rng: :class:`~fgx.mathing.randoming.RandomGenerator`, integer seed,
                or ``None`` for the library-wide default generator.

        Returns:
            Array of shape ``(n, 1)``.

        Raises:
            TypeError: If ``rng`` is not a valid random source.
            ValueError: If ``n`` is negative.
        """
        generator = resolve_rng(rng)
        count = self._sample_count(n)
        return self._samples(generator.uniform(self._lower, self._upper, n=count))

    def max_pdf(self) -> float:
        """Return the maximum density (``1 / (upper - lower)``).

        Returns:
            The largest value of :meth:`pdf`.
        """
        return 1.0 / (self._upper - self._lower)
