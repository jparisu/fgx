"""Histogram-based empirical distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.sampling import _shared
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class HistogramDistribution(Distribution):
    """Empirical distribution based on bins induced by a marginal locality.

    The density at a point is estimated from the proportion of stored samples
    that fall in the same bin, divided by the bin hypervolume. Summary
    statistics and cumulative probabilities are computed empirically from the
    stored sample corpus.
    """

    def __init__(self, samples: ndarray, locality: MarginalLocality) -> None:
        """Initialize the distribution.

        Args:
            samples: One-dimensional samples or an ``(n, d)`` sample matrix.
            locality: Marginal locality whose bins define the histogram.

        Raises:
            TypeError: If ``locality`` is not a :class:`MarginalLocality`.
            ValueError: If the samples are empty or non-finite, their
                dimension does not match the bins, or a sample has no bin.
        """
        normalized_samples = _shared.coerce_sample_matrix(samples)
        if not isinstance(locality, MarginalLocality):
            raise TypeError("locality must be a MarginalLocality instance")
        if normalized_samples.shape[1] != len(locality.bin_limits):
            raise ValueError("sample dimension must match locality bin definitions")
        _, covered = _shared.histogram_bins(
            normalized_samples, bin_limits=locality.bin_limits, mode=locality.limits
        )
        if not np.all(covered):
            raise ValueError("all samples must be covered by the configured locality bins")

        self._sample_matrix = normalized_samples
        self._locality = locality

    @property
    def samples(self) -> ndarray:
        """Return the stored sample matrix."""
        return self._sample_matrix.copy()

    @property
    def locality(self) -> MarginalLocality:
        """Return the marginal locality that defines the bins."""
        return self._locality

    def mean(self) -> ndarray:
        """Return the (weighted) per-dimension empirical mean of the samples.

        Returns:
            Array of shape ``(d,)``.
        """
        return _shared.statistic_mean(self._sample_matrix, weights=self._weights())

    def variance(self) -> ndarray:
        """Return the (weighted) per-dimension empirical variance of the samples.

        Returns:
            Array of shape ``(d,)``.
        """
        return _shared.statistic_variance(self._sample_matrix, weights=self._weights())

    def median(self) -> ndarray:
        """Return the (weighted) per-dimension empirical median of the samples.

        Returns:
            Array of shape ``(d,)``.
        """
        return _shared.statistic_median(self._sample_matrix, weights=self._weights())

    def mode(self) -> ndarray:
        """Return the stored sample row with the largest estimated density.

        Returns:
            Array of shape ``(d,)``.
        """
        return _shared.mode_from_pdf(self._sample_matrix, self.pdf)

    def percentiles(self, percentiles: list[float]) -> ndarray:
        """Return the (weighted) per-dimension empirical quantiles.

        Args:
            percentiles: Probabilities in ``[0, 1]``.

        Returns:
            Array of shape ``(p,)`` for univariate samples, else ``(p, d)``.

        Raises:
            ValueError: If a probability is outside ``[0, 1]``.
        """
        probabilities = self._coerce_percentiles(percentiles)
        return _shared.statistic_percentiles(
            self._sample_matrix,
            probabilities,
            weights=self._weights(),
        )

    def pdf(self, x: ndarray) -> float:
        """Return the histogram density at a point.

        The density is the (weighted) share of samples in the bin of ``x``
        divided by the bin hypervolume (``0`` when ``x`` has no bin).

        Args:
            x: Point of the sample dimension ``d``.

        Returns:
            The density value.

        Raises:
            ValueError: If ``x`` does not match ``d`` or is not finite.
        """
        point = _shared.coerce_point(x, dimension=self._sample_matrix.shape[1])
        return _shared.histogram_pdf(
            samples=self._sample_matrix,
            point=point,
            bin_limits=self.locality.bin_limits,
            mode=self.locality.limits,
            weights=self._weights(),
        )

    def cdf(self, x: ndarray) -> float:
        """Return the (weighted) empirical CDF at a point.

        Args:
            x: Point of the sample dimension ``d``.

        Returns:
            The share of the sample mass with every coordinate ``<= x``.

        Raises:
            ValueError: If ``x`` does not match ``d`` or is not finite.
        """
        point = _shared.coerce_point(x, dimension=self._sample_matrix.shape[1])
        return _shared.empirical_cdf(self._sample_matrix, point, weights=self._weights())

    def sample(self, n: int, rng: RandomGenerator | int | None = None) -> ndarray:
        """Resample stored rows with replacement (weighted for weighted subclasses).

        Args:
            n: Number of rows to draw (non-negative).
            rng: :class:`~fgx.mathing.randoming.RandomGenerator`, integer seed,
                or ``None`` for the library-wide default generator.

        Returns:
            Array of shape ``(n, d)``.

        Raises:
            TypeError: If ``rng`` is not a valid random source.
            ValueError: If ``n`` is negative.
        """
        return _shared.resample_rows(self._sample_matrix, n, rng, weights=self._weights())

    def max_pdf(self) -> float:
        """Return the largest density over the stored sample rows.

        Returns:
            ``max(pdf(row) for row in samples)``.
        """
        return float(max(self.pdf(sample) for sample in self._sample_matrix))

    def _weights(self) -> np.ndarray | None:
        """Return optional weights provided by weighted subclasses."""
        return getattr(self, "_sample_weights", None)
