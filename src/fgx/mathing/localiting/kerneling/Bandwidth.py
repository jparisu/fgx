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

_DEGENERATE_WIDTH = 1.0


class Bandwidth:
    """Wrap an immutable bandwidth matrix for kernel locality computations.

    The wrapped matrix is copied during construction and then exposed through a
    read-only NumPy array so callers can inspect, but not mutate, the bandwidth
    used by kernel-based locality functions.

    This is the bandwidth matrix ``H`` of the paper's Gaussian kernel
    ``K_H(x, x') = det(H)^(-1/2) (2 pi)^(-|S|/2)
    exp(-1/2 (x - x')^T H^(-1) (x - x'))`` (unnumbered equation after the
    l-PDP estimator, paper Eq. (7)).

    Convention:
        The matrix follows the *covariance* parameterization used by
        :class:`~fgx.mathing.localiting.kerneling.Kernel.Kernel`: the scaled
        distance is ``d^2 = delta^T H^{-1} delta`` and the kernel value is
        normalized by ``|H|^{-1/2}``. Consequently the diagonal entries are
        **variances** (``H_ii = h_i^2``), so a per-dimension width (standard
        deviation) ``h`` must be supplied as ``h^2`` to :meth:`from_value`,
        :meth:`from_diagonal` and the constructor. The width-scale
        constructors :meth:`from_widths`, :meth:`from_silverman` and
        :meth:`from_std` square their inputs accordingly, and
        :attr:`widths` returns ``sqrt(diag(H))``.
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
    def widths(self) -> ndarray:
        """Return the per-dimension widths ``h_i = sqrt(H_ii)`` (standard-deviation scale).

        Returns:
            Float array of shape ``(d,)``.
        """
        return np.asarray(np.sqrt(np.clip(np.diag(self._matrix), 0.0, None)), dtype=float)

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
        """Build a one-dimensional bandwidth from a positive scalar variance.

        The constructor returns a ``1 x 1`` diagonal matrix ``[[value]]``, so
        ``value`` is the variance ``h^2`` (use :meth:`from_widths` to pass the
        width ``h``). Higher-dimensional bandwidths can be created with
        :meth:`from_diagonal`.

        Args:
            value: Positive finite variance ``h^2``.

        Returns:
            A ``1 x 1`` bandwidth.

        Raises:
            TypeError: If ``value`` is not a real number.
            ValueError: If ``value`` is not finite and strictly positive.
        """
        scalar = _validate_positive_scalar(value, name="value")
        return cls(np.array([[scalar]], dtype=float))

    @classmethod
    def from_diagonal(cls, values: ndarray) -> Bandwidth:
        """Build a diagonal bandwidth from per-dimension positive variances.

        Args:
            values: One-dimensional array containing the diagonal entry
                ``H_ii = h_i^2`` (a variance) for each feature dimension.

        Returns:
            The diagonal bandwidth ``diag(values)``.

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
    def from_widths(cls, widths: ndarray) -> Bandwidth:
        """Build a diagonal bandwidth from per-dimension widths ``h_i``.

        Width-scale counterpart of :meth:`from_diagonal`: the diagonal entries
        are ``H_ii = h_i^2``, so the effective kernel width of dimension ``i``
        is exactly ``h_i``.

        Args:
            widths: One-dimensional array (or scalar) of positive finite
                widths ``h_i`` (standard-deviation scale).

        Returns:
            The diagonal bandwidth ``diag(widths ** 2)``.

        Raises:
            ValueError: If ``widths`` is empty, has more than one dimension,
                contains non-finite values or includes non-positive entries.
        """
        values = np.asarray(widths, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1:
            raise ValueError("widths must be one-dimensional")
        if values.size == 0:
            raise ValueError("widths must be non-empty")
        if not np.all(np.isfinite(values)):
            raise ValueError("widths must contain only finite entries")
        if np.any(values <= 0.0):
            raise ValueError("widths must be strictly positive")
        return cls.from_diagonal(values**2)

    @classmethod
    def from_silverman(cls, data: ndarray, dimensions: int | None = None) -> Bandwidth:
        """Build Silverman's diagonal bandwidth matrix from sample data.

        Implements the paper's default bandwidth (unnumbered equation after
        the l-PDP estimator, paper Eq. (7))::

            h_j = (4 / ((d + 2) * n)) ** (1 / (d + 4)) * s_j,   H_jj = h_j ** 2

        where ``s_j`` is the sample standard deviation (``ddof=1``) of column
        ``j``, ``n`` the number of samples and ``d = |S|`` the number of
        jointly smoothed dimensions (see :func:`silverman_bandwidth`).

        A constant column has no spread, so its Silverman width is ``0``.
        Only such degenerate dimensions are repaired, with the width
        ``h_j = 1.0``; every other dimension keeps its Silverman width. (A
        constant column of the reference data does not change l-PDP
        weights: all its differences are zero.)

        Args:
            data: One-dimensional samples or an ``(n_samples, n_features)``
                matrix with at least two finite rows.
            dimensions: Number of jointly smoothed dimensions ``d``. ``None``
                (default) uses the number of columns of ``data``.

        Returns:
            The diagonal Silverman bandwidth.

        Raises:
            TypeError: If ``dimensions`` is neither ``None`` nor an integer.
            ValueError: If ``data`` has fewer than two rows, more than two
                dimensions or non-finite values, or ``dimensions < 1``.
        """
        widths = silverman_bandwidth(data, dimensions=dimensions)
        variances = widths**2
        variances = np.where(variances > 0.0, variances, _DEGENERATE_WIDTH**2)
        return cls.from_diagonal(variances)

    @classmethod
    def from_std(cls, data: ndarray, factor: float) -> Bandwidth:
        """Build a diagonal bandwidth from scaled per-dimension standard deviations.

        The target per-dimension width is ``factor * std_j`` (``ddof=1``).
        Under the covariance convention the diagonal entry is its square,
        ``(factor * std_j)^2``, so the effective kernel width is exactly
        ``factor * std_j``.

        Args:
            data: One-dimensional samples or an ``(n_samples, n_features)``
                matrix with at least two finite rows.
            factor: Positive finite scale applied to each standard deviation.

        Returns:
            The diagonal bandwidth.

        Raises:
            TypeError: If ``factor`` is not a real number.
            ValueError: If ``factor`` is not positive, ``data`` is invalid, or
                a column is constant (zero standard deviation).
        """
        factor_value = _validate_positive_scalar(factor, name="factor")
        samples = coerce_sample_matrix(data, min_samples=2)
        diagonal = (factor_value * np.std(samples, axis=0, ddof=1)) ** 2
        return cls.from_diagonal(diagonal)

    def __mul__(self, scalar: float) -> Bandwidth:
        """Return a scaled copy of the bandwidth.

        Every matrix entry is multiplied by ``scalar``; because the entries
        are variances, the widths ``h_i`` scale by ``sqrt(scalar)``.

        Args:
            scalar: Positive finite scale factor applied to every matrix entry.

        Returns:
            The scaled bandwidth.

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
