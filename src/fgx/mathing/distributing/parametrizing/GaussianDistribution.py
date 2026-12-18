"""Gaussian probability distribution."""

from __future__ import annotations

from math import exp, pi, sqrt
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.randoming import RandomGenerator, resolve_rng

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class GaussianDistribution(Distribution):
    """Gaussian distribution parameterized by mean and variance."""

    def __init__(self, mean: float, variance: float) -> None:
        """Initialize the distribution.

        Args:
            mean: Finite mean.
            variance: Positive finite variance.

        Raises:
            ValueError: If ``mean`` is not finite or ``variance`` is not
                positive and finite.
        """
        if not np.isfinite(mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(variance) or variance <= 0.0:
            raise ValueError("variance must be a positive finite value")

        self._mean = float(mean)
        self._variance = float(variance)

    @classmethod
    def from_samples(cls, data: ndarray) -> GaussianDistribution:
        """Estimate Gaussian parameters from univariate empirical samples.

        The fitted parameters are the sample mean and population variance (``ddof=0``).

        Args:
            data: One-dimensional samples or a single-column matrix.

        Returns:
            The fitted distribution.

        Raises:
            ValueError: If the samples are empty, multivariate, non-finite or
                constant.
        """
        samples = cls._coerce_univariate_samples(data)
        return cls(mean=float(np.mean(samples)), variance=float(np.var(samples)))

    def mean(self) -> ndarray:
        """Return the mean of the distribution.

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(self._mean)

    def variance(self) -> ndarray:
        """Return the variance of the distribution.

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(self._variance)

    def median(self) -> ndarray:
        """Return the median of the distribution (equal to the mean).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(self._mean)

    def mode(self) -> ndarray:
        """Return the mode of the distribution (equal to the mean).

        Returns:
            Array of shape ``(1,)``.
        """
        return self._statistic(self._mean)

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
        distribution = NormalDist(mu=self._mean, sigma=sqrt(self._variance))
        values = [
            float("-inf")
            if probability == 0.0
            else float("inf")
            if probability == 1.0
            else distribution.inv_cdf(float(probability))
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
        delta = value - self._mean
        return exp(-(delta**2) / (2.0 * self._variance)) / sqrt(2.0 * pi * self._variance)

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
        return float(NormalDist(mu=self._mean, sigma=sqrt(self._variance)).cdf(value))

    def sample(self, n: int, rng: RandomGenerator | int | None = None) -> ndarray:
        """Draw ``n`` samples as an ``(n, 1)`` array using ``rng.gaussian``.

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
        return self._samples(generator.gaussian(self._mean, sqrt(self._variance), n=count))

    def max_pdf(self) -> float:
        """Return the maximum density (``1 / sqrt(2 pi variance)``, reached at the mean).

        Returns:
            The largest value of :meth:`pdf`.
        """
        return 1.0 / sqrt(2.0 * pi * self._variance)
