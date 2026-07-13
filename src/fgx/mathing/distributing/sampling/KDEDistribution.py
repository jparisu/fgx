"""Kernel-density empirical distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.sampling import _shared
from fgx.mathing.localiting.kerneling import DegeneratedKernel, GaussianKernel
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

    Any :class:`DegeneratedKernel` is accepted, but a normalized
    :class:`~fgx.mathing.localiting.kerneling.Kernel.Kernel` (for example
    :class:`~fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel`)
    is recommended so that :meth:`pdf` integrates to 1 in more than one
    dimension.
    """

    def __init__(self, samples: ndarray, kernel: DegeneratedKernel) -> None:
        normalized_samples = _shared.coerce_sample_matrix(samples)
        if not isinstance(kernel, DegeneratedKernel):
            raise TypeError("kernel must be a DegeneratedKernel instance")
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
    def kernel(self) -> DegeneratedKernel:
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
        values = self.kernel.localities(point, self._sample_matrix)
        weights = self._weights()
        if weights is None:
            return float(np.mean(values))

        return float(np.average(values, weights=weights))

    def pdfs(self, x: ndarray) -> ndarray:
        """Return the density at multiple points using vectorized kernel evaluation.

        Each query point is evaluated against the whole sample corpus in a
        single vectorized ``kernel.localities`` call, avoiding the per-sample
        Python loop of the base implementation.
        """
        points = self._coerce_points(x)
        weights = self._weights()
        densities = np.empty(points.shape[0], dtype=float)
        for index, point in enumerate(points):
            values = self.kernel.localities(point, self._sample_matrix)
            if weights is None:
                densities[index] = float(np.mean(values))
            else:
                densities[index] = float(np.average(values, weights=weights))
        return densities

    def cdf(self, x: ndarray) -> float:
        point = _shared.coerce_point(x, dimension=self._sample_matrix.shape[1])
        return _shared.empirical_cdf(self._sample_matrix, point, weights=self._weights())

    def sample(self, n: int, rng: RandomGenerator) -> ndarray:
        """Draw ``n`` samples from the kernel density estimate.

        A center row is drawn by (weighted) bootstrap. For Gaussian kernels the
        method then adds Gaussian noise with covariance equal to the kernel
        bandwidth, so it samples the *smoothed* density rather than the raw
        empirical corpus. For other kernels, for which kernel-specific noise is
        not implemented, the bootstrap centers are returned unchanged.
        """
        centers = _shared.resample_rows(self._sample_matrix, n, rng, weights=self._weights())
        if n == 0 or not isinstance(self._kernel, GaussianKernel):
            return centers

        noise = _gaussian_kernel_noise(self._kernel.bandwidth.matrix, n, rng)
        return np.asarray(centers + noise, dtype=float)

    def max_pdf(self) -> float:
        return float(max(self.pdf(sample) for sample in self._sample_matrix))

    def _weights(self) -> np.ndarray | None:
        """Return optional weights provided by weighted subclasses."""
        return getattr(self, "_sample_weights", None)


def _gaussian_kernel_noise(covariance: np.ndarray, n: int, rng: RandomGenerator) -> np.ndarray:
    """Return ``(n, d)`` Gaussian noise with the given bandwidth covariance."""
    dimension = covariance.shape[0]
    standard = np.asarray(rng.gaussian(0.0, 1.0, n=n * dimension), dtype=float).reshape(
        n, dimension
    )
    cholesky = np.linalg.cholesky(covariance)
    return np.asarray(standard @ cholesky.T, dtype=float)
