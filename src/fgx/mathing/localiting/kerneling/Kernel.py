"""Abstract kernel locality base class."""

from __future__ import annotations

from abc import abstractmethod
from math import isclose, sqrt
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.Locality import Locality

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class Kernel(Locality):
    """Base class for locality functions derived from kernel evaluations.

    Kernel localities compare two points by first computing a Mahalanobis-style
    scaled distance induced by a bandwidth matrix and then applying a concrete
    kernel formula to that distance. Final locality values are normalized by
    the bandwidth determinant through the factor ``|H|^(-1/2)``.
    """

    def __init__(self, bandwidth: Bandwidth) -> None:
        """Initialize the kernel with a default bandwidth.

        Args:
            bandwidth: Default bandwidth matrix used when no explicit override
                is supplied to :meth:`locality`.
        """
        if not isinstance(bandwidth, Bandwidth):
            raise TypeError("bandwidth must be a Bandwidth instance")

        self._bandwidth = bandwidth

    @property
    def bandwidth(self) -> Bandwidth:
        """Return the default bandwidth used by the kernel."""
        return self._bandwidth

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
        :meth:`_apply`, and the normalized kernel value is then scaled by
        ``|H|^(-1/2)``. Identical points return the bandwidth-scaled
        :meth:`_max_locality`, while non-finite distances fall back to
        :meth:`min_locality`.
        """
        active_bandwidth = self.bandwidth if bandwidth is None else bandwidth
        if not isinstance(active_bandwidth, Bandwidth):
            raise TypeError("bandwidth must be a Bandwidth instance")

        first = _coerce_point(point1)
        second = _coerce_point(point2)
        if first.shape != second.shape:
            raise ValueError("points must share the same shape")
        if active_bandwidth.matrix.shape != (first.size, first.size):
            raise ValueError("bandwidth dimensions must match the point dimension")
        if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
            return self.min_locality()
        if np.array_equal(first, second):
            return self._apply_bandwidth(self._max_locality(), active_bandwidth)

        try:
            inverse_bandwidth = np.linalg.inv(active_bandwidth.matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError("bandwidth matrix must be invertible") from error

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

    def max_locality(self) -> float:
        """Return the maximum locality value under the default bandwidth."""
        return self._apply_bandwidth(self._max_locality(), self.bandwidth)

    @abstractmethod
    def _apply(self, distance: float) -> float:
        """Return the normalized kernel value for a non-negative distance."""

    @abstractmethod
    def _max_locality(self) -> float:
        """Return the normalized maximum kernel value before bandwidth scaling."""

    def _apply_bandwidth(self, value: float, bandwidth: Bandwidth) -> float:
        """Scale a normalized kernel value by the bandwidth determinant."""
        determinant = float(np.linalg.det(bandwidth.matrix))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("bandwidth matrix must have a positive determinant")

        return float(value) / sqrt(determinant)


def _coerce_point(point: ndarray) -> np.ndarray:
    """Return a point as a one-dimensional float array."""
    array = np.asarray(point, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)
    return array.reshape(-1)
