"""Bandwidth matrix wrapper used by kernel-based locality implementations."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class Bandwidth:
    """Wrap an immutable bandwidth matrix for kernel locality computations.

    The wrapped matrix is copied during construction and then exposed through a
    read-only NumPy array so callers can inspect, but not mutate, the bandwidth
    used by kernel-based locality functions.
    """

    def __init__(self, matrix: ndarray) -> None:
        """Initialize the bandwidth from a finite square matrix.

        Args:
            matrix: Square ``d x d`` matrix representing the bandwidth for a
                ``d``-dimensional locality computation.

        Raises:
            ValueError: If ``matrix`` is empty, not two-dimensional, not
                square, or contains non-finite values.
        """
        matrix_array = np.asarray(matrix, dtype=float)
        if matrix_array.ndim != 2:
            raise ValueError("matrix must be two-dimensional")
        if matrix_array.shape[0] != matrix_array.shape[1]:
            raise ValueError("matrix must be square")
        if matrix_array.shape[0] == 0:
            raise ValueError("matrix must be non-empty")
        if not np.all(np.isfinite(matrix_array)):
            raise ValueError("matrix must contain only finite values")

        self._matrix = matrix_array.copy()
        self._matrix.setflags(write=False)

    @property
    def matrix(self) -> ndarray:
        """Return the read-only bandwidth matrix."""
        return self._matrix

    @classmethod
    def from_value(cls, value: float) -> Bandwidth:
        """Build a one-dimensional bandwidth from a positive scalar value.

        The constructor returns a ``1 x 1`` diagonal matrix ``[[value]]``.
        Higher-dimensional isotropic bandwidths can be created with
        :meth:`from_diagonal`.
        """
        scalar = _validate_positive_scalar(value, name="value")
        return cls(np.array([[scalar]], dtype=float))

    @classmethod
    def from_diagonal(cls, values: ndarray) -> Bandwidth:
        """Build a diagonal bandwidth from per-dimension positive values.

        Args:
            values: One-dimensional array containing the bandwidth value for
                each feature dimension.

        Raises:
            ValueError: If the input is empty, not one-dimensional, contains
                non-finite values, or includes non-positive entries.
        """
        diagonal = np.asarray(values, dtype=float)
        if diagonal.ndim != 1:
            raise ValueError("values must be one-dimensional")
        if diagonal.size == 0:
            raise ValueError("values must be non-empty")
        if not np.all(np.isfinite(diagonal)):
            raise ValueError("values must contain only finite entries")
        if np.any(diagonal <= 0.0):
            raise ValueError("values must be strictly positive")

        return cls(np.diag(diagonal))

    @classmethod
    def from_silverman(cls, data: ndarray) -> Bandwidth:
        """Build a diagonal bandwidth using Silverman's rule of thumb.

        For each dimension ``j`` the diagonal entry is computed as
        ``h_j = 1.06 * s_j * n^(-1/5)``, where ``s_j`` is the sample standard
        deviation of that dimension and ``n`` is the number of samples.
        """
        samples = _coerce_sample_matrix(data)
        sample_count = samples.shape[0]
        diagonal = 1.06 * np.std(samples, axis=0, ddof=1) * sample_count ** (-1.0 / 5.0)
        return cls.from_diagonal(diagonal)

    @classmethod
    def from_std(cls, data: ndarray, factor: float) -> Bandwidth:
        """Build a diagonal bandwidth from scaled per-dimension standard deviations.

        Each diagonal entry is computed as ``factor * std_j`` using the sample
        standard deviation for dimension ``j``.
        """
        factor_value = _validate_positive_scalar(factor, name="factor")
        samples = _coerce_sample_matrix(data)
        diagonal = factor_value * np.std(samples, axis=0, ddof=1)
        return cls.from_diagonal(diagonal)

    def __mul__(self, scalar: float) -> Bandwidth:
        """Return a scaled copy of the bandwidth.

        Args:
            scalar: Positive finite scale factor applied to every matrix entry.

        Raises:
            TypeError: If ``scalar`` is not numeric.
            ValueError: If ``scalar`` is not finite and strictly positive.
        """
        scalar_value = _validate_positive_scalar(scalar, name="scalar")
        return Bandwidth(self.matrix * scalar_value)


def _coerce_sample_matrix(data: ndarray) -> np.ndarray:
    """Return sample data as a two-dimensional ``(n_samples, n_features)`` array."""
    samples = np.asarray(data, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("data must be one-dimensional or two-dimensional")

    if samples.shape[0] < 2:
        raise ValueError("data must contain at least two samples")
    if not np.all(np.isfinite(samples)):
        raise ValueError("data must contain only finite values")

    return samples


def _validate_positive_scalar(value: float, *, name: str) -> float:
    """Return a finite positive scalar value."""
    if not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")

    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    if scalar <= 0.0:
        raise ValueError(f"{name} must be strictly positive")

    return scalar
