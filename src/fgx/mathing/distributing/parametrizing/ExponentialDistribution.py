"""Exponential probability distribution."""

from __future__ import annotations

from math import exp, log
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator, resolve_rng

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class ExponentialDistribution(Distribution):
    """Exponential distribution parameterized by a positive rate."""

    def __init__(self, rate: float) -> None:
        """Initialize the distribution.

        Args:
            rate: Positive finite rate ``lambda``.

        Raises:
            ValueError: If ``rate`` is not positive and finite.
        """
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("rate must be a positive finite value")

        self._rate = float(rate)

    @classmethod
    def from_samples(cls, data: ndarray) -> ExponentialDistribution:
        """Estimate the rate parameter from univariate empirical samples.

        The fitted parameters are the rate = 1 / sample mean.

        Args:
            data: One-dimensional samples or a single-column matrix.

        Returns:
            The fitted distribution.

        Raises:
            ValueError: If the samples are empty, multivariate, non-finite,
                negative, or have a zero mean.
        """
        samples = cls._coerce_univariate_samples(data)
        if np.any(samples < 0.0):
            raise ValueError("exponential samples must be non-negative")
        empirical_mean = float(np.mean(samples))
        if empirical_mean <= 0.0:
            raise ValueError("sample mean must be positive")

        return cls(rate=1.0 / empirical_mean)

    def mean(self) -> ndarray:
        """Return the mean of the distribution (``1 / rate``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(1.0 / self._rate)

    def variance(self) -> ndarray:
        """Return the variance of the distribution (``1 / rate^2``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(1.0 / (self._rate**2))

    def median(self) -> ndarray:
        """Return the median of the distribution (``ln(2) / rate``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(log(2.0) / self._rate)

    def mode(self) -> ndarray:
        """Return the mode of the distribution (``0``).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(0.0)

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
        values = [
            0.0
            if probability == 0.0
            else float("inf")
            if probability == 1.0
            else -log(1.0 - float(probability)) / self._rate
            for probability in probabilities
        ]
        return np.asarray(values, dtype=float)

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
        if value < 0.0:
            return 0.0
        return self._rate * exp(-self._rate * value)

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
        if value < 0.0:
            return 0.0
        return 1.0 - exp(-self._rate * value)

    def sample(self, n: int, rng: RandomGenerator | int | None = None) -> ndarray:
        """Draw ``n`` samples as an ``(n, 1)`` array using ``rng.exponential``.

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
        return self._samples(generator.exponential(self._rate, n=count))

    def max_pdf(self) -> float:
        """Return the maximum density (``rate``, reached at ``0``).

        Returns:
            The largest value of :meth:`pdf`.
        """
        return self._rate
