"""Abstract degenerated (unnormalized) kernel locality base class."""

from __future__ import annotations

from abc import abstractmethod
from math import isclose, sqrt
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix
from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.Locality import Locality

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class DegeneratedKernel(Locality):
    """Base class for locality functions derived from kernel evaluations.

    Kernel localities compare two points by first computing a Mahalanobis-style
    scaled distance induced by a bandwidth matrix and then applying a concrete
    kernel formula to that distance. Final locality values are scaled by the
    bandwidth determinant through the factor ``|H|^(-1/2)``.

    A ``DegeneratedKernel`` is a valid :class:`~fgx.mathing.localiting.Locality`
    but is **not required to integrate to 1** over the feature space: the
    concrete kernels apply their one-dimensional normalization constant to the
    scalar scaled distance, which is correct in one dimension but leaves an
    unnormalized (degenerated) density in higher dimensions. This is sufficient
    for local-PDP weighting, where locality values are only used relatively and
    are normalized downstream. When a kernel that integrates to 1 is required
    (for example in kernel density estimation), use the normalized
    :class:`~fgx.mathing.localiting.kerneling.Kernel.Kernel` subclasses.

    In the paper these kernels play the role of ``K_HS(x_S, x_S^(i))``: the
    weights of the l-PDP estimator (paper Eq. (7)), whose sum over the
    instances is the normalization factor ``K_{x_S} ~= N p(x_S)``. Because
    l-PDP divides by that sum, any constant factor of the kernel cancels.
    """

    def __init__(self, bandwidth: Bandwidth) -> None:
        """Initialize the kernel with a default bandwidth.

        Args:
            bandwidth: Default bandwidth matrix used when no explicit override
                is supplied to :meth:`locality`.

        Raises:
            TypeError: If ``bandwidth`` is not a :class:`Bandwidth`.
        """
        if not isinstance(bandwidth, Bandwidth):
            raise TypeError("bandwidth must be a Bandwidth instance")

        self._bandwidth = bandwidth

    @property
    def bandwidth(self) -> Bandwidth:
        """Return the default bandwidth used by the kernel."""
        return self._bandwidth

    @property
    def dimension(self) -> int:
        """Return the point dimension ``d`` of the ``d x d`` default bandwidth."""
        return int(self._bandwidth.matrix.shape[0])

    def locality(
        self,
        point1: ndarray,
        point2: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> float:
        """Return the kernel locality between two points.

        The method computes the scaled distance
        ``d = sqrt((p1 - p2)^T H^(-1) (p1 - p2))`` where ``H`` is the active
        bandwidth matrix. The resulting distance is passed to
        :meth:`_apply`, and the kernel value is then scaled by
        ``|H|^(-1/2)``. Identical points return the bandwidth-scaled
        :meth:`_max_locality`, while non-finite distances fall back to
        :meth:`min_locality`.

        Args:
            point1: First point of dimension ``d``.
            point2: Second point of dimension ``d``.
            bandwidth: Optional bandwidth overriding :attr:`bandwidth`.

        Returns:
            The kernel locality ``|H|^(-1/2) K(d)``.

        Raises:
            TypeError: If ``bandwidth`` is not a :class:`Bandwidth`.
            ValueError: If the points differ in shape or the bandwidth does
                not match their dimension.
        """
        active_bandwidth = self.bandwidth if bandwidth is None else bandwidth
        if not isinstance(active_bandwidth, Bandwidth):
            raise TypeError("bandwidth must be a Bandwidth instance")

        first = coerce_point(point1)
        second = coerce_point(point2)
        if first.shape != second.shape:
            raise ValueError("points must share the same shape")
        if active_bandwidth.matrix.shape != (first.size, first.size):
            raise ValueError("bandwidth dimensions must match the point dimension")
        if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
            return self.min_locality()
        if np.array_equal(first, second):
            return self._apply_bandwidth(self._max_locality(), active_bandwidth)

        inverse_bandwidth = active_bandwidth.inverse

        difference = first - second
        distance_squared = float(difference.T @ inverse_bandwidth @ difference)
        distance = sqrt(max(distance_squared, 0.0))
        if not np.isfinite(distance):
            return self.min_locality()
        if isclose(distance, 0.0):
            return self._apply_bandwidth(self._max_locality(), active_bandwidth)

        value = self._apply_bandwidth(self._apply(distance), active_bandwidth)
        if not isinstance(value, Real):
            raise TypeError("kernel application must return a real number")

        return float(value)

    def localities(
        self,
        point: ndarray,
        references: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> ndarray:
        """Return kernel localities of ``point`` against each reference row.

        Vectorized counterpart of :meth:`locality`: given a single point and an
        ``(n, d)`` matrix of reference rows, return an ``(n,)`` array whose
        entries equal :meth:`locality` evaluated row by row. Because the scaled
        distance is symmetric, ``localities(p, R)[i]`` equals
        ``locality(R[i], p)``.

        Args:
            point: Point of dimension ``d``.
            references: ``(n, d)`` matrix of reference rows.
            bandwidth: Optional bandwidth overriding :attr:`bandwidth`.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            TypeError: If ``bandwidth`` is not a :class:`Bandwidth`.
            ValueError: If ``references`` cannot be read as rows of ``d``
                values or the bandwidth does not match ``d``.
        """
        active_bandwidth = self.bandwidth if bandwidth is None else bandwidth
        if not isinstance(active_bandwidth, Bandwidth):
            raise TypeError("bandwidth must be a Bandwidth instance")

        first = coerce_point(point)
        dimension = first.size
        matrix = coerce_reference_matrix(references, dimension)
        if active_bandwidth.matrix.shape != (dimension, dimension):
            raise ValueError("bandwidth dimensions must match the point dimension")

        minimum = self.min_locality()
        if not np.all(np.isfinite(first)):
            return np.full(matrix.shape[0], minimum, dtype=float)

        max_value = self._apply_bandwidth(self._max_locality(), active_bandwidth)
        difference = matrix - first
        distance_squared = np.einsum(
            "ni,ij,nj->n", difference, active_bandwidth.inverse, difference
        )
        distances = np.sqrt(np.clip(distance_squared, 0.0, None))

        values = self._apply_array(distances) / active_bandwidth.sqrt_determinant
        values = np.where(np.isclose(distances, 0.0), max_value, values)
        values = np.where(np.isfinite(distances), values, minimum)
        finite_rows = np.all(np.isfinite(matrix), axis=1)
        values = np.where(finite_rows, values, minimum)
        return np.asarray(values, dtype=float)

    def max_locality(self) -> float:
        """Return the maximum locality value under the default bandwidth.

        Returns:
            The locality of two identical points.
        """
        return self._apply_bandwidth(self._max_locality(), self.bandwidth)

    def marginal(self, dimension: int) -> DegeneratedKernel:
        """Return the one-dimensional kernel of a single dimension.

        The returned kernel has the same type and formula as this one, with the
        ``1 x 1`` bandwidth ``[[H[dimension, dimension]]]``. It is the kernel to
        use for a density of that one feature (for example a distribution-row
        KDE line), so the line follows the same locality as the l-PDP.

        Subclasses whose constructor takes more than a :class:`Bandwidth` must
        override this method.

        Args:
            dimension: Index of the dimension, in ``[0, d)``.

        Returns:
            The one-dimensional kernel of that dimension.

        Raises:
            TypeError: If ``dimension`` is not an integer.
            ValueError: If ``dimension`` is out of range.
        """
        index = _validate_dimension(dimension, self.bandwidth.matrix.shape[0])
        matrix = self.bandwidth.matrix[index : index + 1, index : index + 1]
        return type(self)(Bandwidth(matrix))

    @abstractmethod
    def _apply(self, distance: float) -> float:
        """Return the kernel value for a non-negative scaled distance."""

    def _apply_array(self, distances: ndarray) -> ndarray:
        """Return kernel values for an array of non-negative scaled distances.

        The default implementation applies the scalar :meth:`_apply` elementwise
        so every kernel is correct out of the box; concrete kernels may override
        it with a vectorized formula for speed.
        """
        array = np.asarray(distances, dtype=float)
        values = np.asarray(
            [self._apply(float(entry)) for entry in array.reshape(-1)],
            dtype=float,
        )
        return values.reshape(array.shape)

    @abstractmethod
    def _max_locality(self) -> float:
        """Return the maximum kernel value before bandwidth scaling."""

    def _apply_bandwidth(self, value: float, bandwidth: Bandwidth) -> float:
        """Scale a kernel value by the bandwidth determinant."""
        return float(value) / bandwidth.sqrt_determinant


def _validate_dimension(dimension: int, size: int) -> int:
    """Return ``dimension`` when it is an integer index in ``[0, size)``."""
    if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)):
        raise TypeError("dimension must be an integer")
    index = int(dimension)
    if not 0 <= index < size:
        raise ValueError(f"dimension must be in [0, {size})")
    return index
