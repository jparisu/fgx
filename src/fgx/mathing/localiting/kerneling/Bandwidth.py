"""Bandwidth matrix wrapper used by kernel-based locality implementations."""

from __future__ import annotations

from math import sqrt
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_sample_matrix
from fgx.mathing.localiting.silverman_bandwidth import silverman_bandwidth

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class Bandwidth:
    """Wrap an immutable bandwidth matrix for kernel locality computations.

    The wrapped matrix is copied during construction and then exposed through a
    read-only NumPy array so callers can inspect, but not mutate, the bandwidth
    used by kernel-based locality functions.

    Convention:
        The matrix follows the *covariance* parameterization used by
        :class:`~fgx.mathing.localiting.kerneling.Kernel.Kernel`: the scaled
        distance is ``d^2 = delta^T H^{-1} delta`` and the kernel value is
        normalized by ``|H|^{-1/2}``. Consequently the diagonal entries are
        **variances** (``sigma^2``), so a per-dimension bandwidth (standard
        deviation) ``h`` must be supplied as ``h^2``. The
        standard-deviation-scale constructors :meth:`from_silverman` and
        :meth:`from_std` square their inputs accordingly.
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
        self._inverse: ndarray | None = None
        self._determinant: float | None = None
        self._sqrt_determinant: float | None = None

    @property
    def matrix(self) -> ndarray:
        """Return the read-only bandwidth matrix."""
        return self._matrix

    @property
    def inverse(self) -> ndarray:
        """Return the cached read-only inverse of the bandwidth matrix.

        The inverse is computed once on first access and reused thereafter,
        which is safe because the underlying matrix is immutable.

        Raises:
            ValueError: If the bandwidth matrix is not invertible.
        """
        if self._inverse is None:
            try:
                inverse = np.linalg.inv(self._matrix)
            except np.linalg.LinAlgError as error:
                raise ValueError("bandwidth matrix must be invertible") from error
            inverse.setflags(write=False)
            self._inverse = inverse
        return self._inverse

    @property
    def determinant(self) -> float:
        """Return the cached determinant of the bandwidth matrix."""
        if self._determinant is None:
            self._determinant = float(np.linalg.det(self._matrix))
        return self._determinant

    @property
    def sqrt_determinant(self) -> float:
        """Return the cached square root of the bandwidth determinant.

        Raises:
            ValueError: If the determinant is not finite and strictly positive.
        """
        if self._sqrt_determinant is None:
            determinant = self.determinant
            if not np.isfinite(determinant) or determinant <= 0.0:
                raise ValueError("bandwidth matrix must have a positive determinant")
            self._sqrt_determinant = sqrt(determinant)
        return self._sqrt_determinant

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

        For each dimension ``j`` the Silverman bandwidth (a standard deviation)
        is ``h_j = 1.06 * s_j * n^(-1/5)``, where ``s_j`` is the sample standard
        deviation of that dimension and ``n`` is the number of samples. Because
        the matrix follows the covariance convention (diagonal entries are
        variances), the diagonal entry is ``h_j^2`` so the effective kernel
        bandwidth is exactly ``h_j``.
        """
        return cls.from_diagonal(silverman_bandwidth(data) ** 2)

    @classmethod
    def from_std(cls, data: ndarray, factor: float) -> Bandwidth:
        """Build a diagonal bandwidth from scaled per-dimension standard deviations.

        The target per-dimension bandwidth is ``factor * std_j`` (a standard
        deviation). Under the covariance convention the diagonal entry is its
        square, ``(factor * std_j)^2``, so the effective kernel bandwidth is
        exactly ``factor * std_j``.
        """
        factor_value = _validate_positive_scalar(factor, name="factor")
        samples = coerce_sample_matrix(data, min_samples=2)
        diagonal = (factor_value * np.std(samples, axis=0, ddof=1)) ** 2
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
