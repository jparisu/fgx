"""Kernel-density empirical distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.sampling import _shared
from fgx.mathing.localiting.kerneling import DegeneratedKernel, GaussianKernel
from fgx.mathing.randoming import RandomGenerator, resolve_rng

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
        """Initialize the distribution.

        Args:
            samples: One-dimensional samples or an ``(n, d)`` sample matrix.
            kernel: Kernel whose bandwidth matches the sample dimension.

        Raises:
            TypeError: If ``kernel`` is not a :class:`DegeneratedKernel`.
            ValueError: If the samples are empty or non-finite, or the kernel
                bandwidth does not match their dimension.
        """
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
        """Return the kernel density estimate at a point.

        The density is the (weighted) mean of the kernel localities between
        ``x`` and the stored samples (the KDE of paper Eq. (6)).

        Args:
            x: Point of the sample dimension ``d``.

        Returns:
            The density value.

        Raises:
            ValueError: If ``x`` does not match ``d`` or is not finite.
        """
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

        Args:
            x: One-dimensional array of scalar points or an ``(n, d)`` matrix.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``x`` has more than two dimensions or non-finite
                values.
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
        """Draw ``n`` samples from the kernel density estimate.

        A center row is drawn by (weighted) bootstrap. For Gaussian kernels the
        method then adds Gaussian noise with covariance equal to the kernel
        bandwidth, so it samples the *smoothed* density rather than the raw
        empirical corpus. For other kernels, for which kernel-specific noise is
        not implemented, the bootstrap centers are returned unchanged.

        Args:
            n: Number of samples to draw (non-negative).
            rng: :class:`~fgx.mathing.randoming.RandomGenerator`, integer seed,
                or ``None`` for the library-wide default generator.

        Returns:
            Array of shape ``(n, d)``.

        Raises:
            TypeError: If ``rng`` is not a valid random source.
            ValueError: If ``n`` is negative.
        """
        generator = resolve_rng(rng)
        centers = _shared.resample_rows(self._sample_matrix, n, generator, weights=self._weights())
        if n == 0 or not isinstance(self._kernel, GaussianKernel):
            return centers

        noise = _gaussian_kernel_noise(self._kernel.bandwidth.matrix, n, generator)
        return np.asarray(centers + noise, dtype=float)

    def max_pdf(self) -> float:
        """Return the largest density over the stored sample rows.

        Returns:
            ``max(pdf(row) for row in samples)``.
        """
        return float(max(self.pdf(sample) for sample in self._sample_matrix))

    def _weights(self) -> np.ndarray | None:
        """Return optional weights provided by weighted subclasses."""
        return getattr(self, "_sample_weights", None)


def _gaussian_kernel_noise(covariance: np.ndarray, n: int, rng: RandomGenerator) -> np.ndarray:
    """Return ``(n, d)`` Gaussian noise with the given bandwidth covariance."""
    dimension = covariance.shape[0]
    standard = rng.gaussian(0.0, 1.0, n=n * dimension).reshape(n, dimension)
    cholesky = np.linalg.cholesky(covariance)
    return np.asarray(standard @ cholesky.T, dtype=float)
