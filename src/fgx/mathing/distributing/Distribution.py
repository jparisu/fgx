"""Abstract probability distribution contract.

The base class defines single-point evaluation methods together with batch
helpers for univariate distributions. Concrete subclasses are expected to
accept scalar points as ``ndarray`` values with one element and to return
summary statistics as ``(1,)`` arrays for consistency with future higher-
dimensional extensions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray

    from fgx.mathing.randoming import RandomGenerator
else:
    ndarray = Any
    RandomGenerator = Any


class Distribution(ABC):
    """Define the common contract for probability distributions.

    The contract separates single-point evaluation (:meth:`pdf`, :meth:`cdf`)
    from batch evaluation (:meth:`pdfs`, :meth:`cdfs`). The default batch
    helpers treat one-dimensional inputs as batches of scalar points and
    two-dimensional inputs as explicit ``(n_points, point_dimension)`` arrays.
    """

    @abstractmethod
    def mean(self) -> ndarray:
        """Return the mean of the distribution.

        Returns:
            Array of shape ``(d,)`` (``(1,)`` for univariate distributions).
        """

    @abstractmethod
    def variance(self) -> ndarray:
        """Return the per-dimension variance of the distribution.

        Returns:
            Array of shape ``(d,)`` (``(1,)`` for univariate distributions).
        """

    @abstractmethod
    def median(self) -> ndarray:
        """Return the per-dimension median of the distribution.

        Returns:
            Array of shape ``(d,)`` (``(1,)`` for univariate distributions).
        """

    @abstractmethod
    def mode(self) -> ndarray:
        """Return a mode (a point of maximal density) of the distribution.

        Returns:
            Array of shape ``(d,)`` (``(1,)`` for univariate distributions).
        """

    @abstractmethod
    def percentiles(self, percentiles: list[float]) -> ndarray:
        """Return the quantiles at the requested probabilities.

        Args:
            percentiles: Probabilities in ``[0, 1]``.

        Returns:
            Array with one quantile per probability.

        Raises:
            ValueError: If a probability is outside ``[0, 1]``.
        """

    @abstractmethod
    def pdf(self, x: ndarray) -> float:
        """Return the density evaluated at a single point.

        Args:
            x: Point of the distribution dimension.

        Returns:
            The density value.
        """

    @abstractmethod
    def cdf(self, x: ndarray) -> float:
        """Return the cumulative probability evaluated at a single point.

        Args:
            x: Point of the distribution dimension.

        Returns:
            The cumulative probability.
        """

    def pdfs(self, x: ndarray) -> ndarray:
        """Return the density evaluated at multiple points.

        Args:
            x: One-dimensional array of scalar points or an ``(n, d)`` matrix.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``x`` has more than two dimensions or non-finite
                values.
        """
        points = self._coerce_points(x)
        return np.asarray([self.pdf(point) for point in points], dtype=float)

    def cdfs(self, x: ndarray) -> ndarray:
        """Return the cumulative probability evaluated at multiple points.

        Args:
            x: One-dimensional array of scalar points or an ``(n, d)`` matrix.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``x`` has more than two dimensions or non-finite
                values.
        """
        points = self._coerce_points(x)
        return np.asarray([self.cdf(point) for point in points], dtype=float)

    @abstractmethod
    def sample(self, n: int, rng: RandomGenerator | int | None = None) -> ndarray:
        """Draw ``n`` samples from the distribution.

        Implementations resolve ``rng`` with
        :func:`~fgx.mathing.randoming.resolve_rng`, so the call is
        reproducible from a seed.

        Args:
            n: Number of samples to draw (non-negative).
            rng: Random source: a :class:`~fgx.mathing.randoming.RandomGenerator`,
                an integer seed, or ``None`` for the library-wide default
                generator (see :func:`~fgx.mathing.randoming.set_seed`).

        Returns:
            Array of shape ``(n, d)`` with one sample per row.

        Raises:
            TypeError: If ``rng`` is not a valid random source.
            ValueError: If ``n`` is negative.
        """

    @abstractmethod
    def max_pdf(self) -> float:
        """Return the maximum density supported by the distribution.

        Returns:
            The largest value of :meth:`pdf`.
        """

    @staticmethod
    def _coerce_point(x: ndarray) -> np.ndarray:
        """Return a finite point as a one-dimensional float array."""
        point = np.asarray(x, dtype=float)
        if point.ndim == 0:
            point = point.reshape(1)
        else:
            point = point.reshape(-1)
        if not np.all(np.isfinite(point)):
            raise ValueError("point must contain only finite values")

        return point

    @classmethod
    def _coerce_univariate_point(cls, x: ndarray) -> float:
        """Return a single finite scalar point."""
        point = cls._coerce_point(x)
        if point.size != 1:
            raise ValueError("point must represent a single univariate value")

        return float(point[0])

    @staticmethod
    def _coerce_points(x: ndarray) -> np.ndarray:
        """Return batch evaluation points as a two-dimensional array."""
        points = np.asarray(x, dtype=float)
        if points.ndim == 0:
            points = points.reshape(1, 1)
        elif points.ndim == 1:
            points = points.reshape(-1, 1)
        elif points.ndim != 2:
            raise ValueError("batch input must be one-dimensional or two-dimensional")
        if not np.all(np.isfinite(points)):
            raise ValueError("batch input must contain only finite values")

        return points

    @staticmethod
    def _coerce_univariate_samples(data: ndarray) -> np.ndarray:
        """Return finite univariate samples as a one-dimensional float array."""
        samples = np.asarray(data, dtype=float)
        if samples.ndim == 1:
            normalized = samples
        elif samples.ndim == 2 and samples.shape[1] == 1:
            normalized = samples.reshape(-1)
        elif samples.ndim == 2:
            raise ValueError("data must be univariate")
        else:
            raise ValueError("data must be one-dimensional or a single-column matrix")
        if normalized.size == 0:
            raise ValueError("data must contain at least one sample")
        if not np.all(np.isfinite(normalized)):
            raise ValueError("data must contain only finite values")

        return normalized

    @staticmethod
    def _coerce_percentiles(percentiles: list[float]) -> np.ndarray:
        """Return percentile probabilities as a validated one-dimensional array."""
        probabilities = np.asarray(percentiles, dtype=float)
        if probabilities.ndim != 1:
            raise ValueError("percentiles must be one-dimensional")
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("percentiles must lie within [0, 1]")

        return probabilities

    @staticmethod
    def _statistic(value: float) -> np.ndarray:
        """Return a scalar statistic in the standard univariate shape."""
        return np.asarray([value], dtype=float)

    @staticmethod
    def _samples(values: ndarray) -> np.ndarray:
        """Return sampled scalar values as an ``(n, 1)`` array."""
        return np.asarray(values, dtype=float).reshape(-1, 1)

    @staticmethod
    def _sample_count(n: int) -> int:
        """Return ``n`` validated as a non-negative sample count."""
        if n < 0:
            raise ValueError("n must be non-negative")
        return int(n)
