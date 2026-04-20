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
        normalized_samples = _shared.coerce_sample_matrix(samples)
        if not isinstance(locality, MarginalLocality):
            raise TypeError("locality must be a MarginalLocality instance")
        if normalized_samples.shape[1] != len(locality.bin_limits):
            raise ValueError("sample dimension must match locality bin definitions")
        if any(
            _shared.histogram_bin(sample, bin_limits=locality.bin_limits, mode=locality.limits)
            is None
            for sample in normalized_samples
        ):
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
        return _shared.statistic_mean(self._sample_matrix, weights=self._weights())

    def variance(self) -> ndarray:
        return _shared.statistic_variance(self._sample_matrix, weights=self._weights())

    def median(self) -> ndarray:
        return _shared.statistic_median(self._sample_matrix, weights=self._weights())

    def mode(self) -> ndarray:
        return _shared.mode_from_pdf(self._sample_matrix, self.pdf)

    def percentiles(self, percentiles: list[float]) -> ndarray:
        probabilities = self._coerce_percentiles(percentiles)
        return _shared.statistic_percentiles(
            self._sample_matrix,
            probabilities,
            weights=self._weights(),
        )

    def pdf(self, x: ndarray) -> float:
        point = _shared.coerce_point(x, dimension=self._sample_matrix.shape[1])
        return _shared.histogram_pdf(
            samples=self._sample_matrix,
            point=point,
            bin_limits=self.locality.bin_limits,
            mode=self.locality.limits,
            weights=self._weights(),
        )

    def cdf(self, x: ndarray) -> float:
        point = _shared.coerce_point(x, dimension=self._sample_matrix.shape[1])
        return _shared.empirical_cdf(self._sample_matrix, point, weights=self._weights())

    def sample(self, n: int, rng: RandomGenerator) -> ndarray:
        """Resample stored rows with replacement using ``rng``."""
        return _shared.resample_rows(self._sample_matrix, n, rng, weights=self._weights())

    def max_pdf(self) -> float:
        return float(max(self.pdf(sample) for sample in self._sample_matrix))

    def _weights(self) -> np.ndarray | None:
        """Return optional weights provided by weighted subclasses."""
        return getattr(self, "_sample_weights", None)
