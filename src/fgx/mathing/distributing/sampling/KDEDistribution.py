"""Kernel-density empirical distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.sampling import _shared
from fgx.mathing.localiting.kerneling import Kernel
from fgx.mathing.randoming import RandomGenerator

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class KDEDistribution(Distribution):
    """Empirical distribution based on kernel density estimation.

    The density at a point is the average kernel locality between that point
    and the stored sample rows. Summary statistics and cumulative
    probabilities remain empirical statistics of the stored sample corpus.
    """

    def __init__(self, samples: ndarray, kernel: Kernel) -> None:
        normalized_samples = _shared.coerce_sample_matrix(samples)
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be a Kernel instance")
        if kernel.bandwidth.matrix.shape != (
            normalized_samples.shape[1],
            normalized_samples.shape[1],
        ):
            raise ValueError("kernel bandwidth must match the sample dimension")

        self._sample_matrix = normalized_samples
        self._kernel = kernel

    @property
    def samples(self) -> ndarray:
        """Return the stored sample matrix."""
        return self._sample_matrix.copy()

    @property
    def kernel(self) -> Kernel:
        """Return the kernel used for density evaluation."""
        return self._kernel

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
        values = np.asarray(
            [self.kernel.locality(sample, point) for sample in self._sample_matrix],
            dtype=float,
        )
        weights = self._weights()
        if weights is None:
            return float(np.mean(values))

        return float(np.average(values, weights=weights))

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
