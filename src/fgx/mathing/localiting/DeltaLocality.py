"""Delta locality implementation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from math import sqrt
from typing import TYPE_CHECKING, Any, SupportsFloat, cast

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix
from fgx.mathing.localiting.Locality import Locality

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class DeltaLocality(Locality):
    """Return a constant locality when two points are equal within a tolerance.

    The comparison uses the Euclidean norm of the element-wise difference
    between both points. Equal points get the configured :attr:`value`
    (``1.0`` by default); every other pair gets ``0.0``.
    """

    def __init__(self, tolerance: float = 0.0, value: float = 1.0) -> None:
        """Initialize the equality tolerance and the locality of equal points.

        Args:
            tolerance: Maximum Euclidean distance for which two points are
                still considered identical. It must be non-negative.
            value: Locality returned for two points equal within
                ``tolerance``. It must lie in the closed interval
                ``[0.0, 1.0]``.

        Raises:
            ValueError: If ``tolerance`` is negative or ``value`` is outside
                ``[0.0, 1.0]``.
        """
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")
        if not 0.0 <= value <= 1.0:
            raise ValueError("value must be within [0, 1]")

        self._tolerance = tolerance
        self._value = value

    @property
    def tolerance(self) -> float:
        """Return the configured tolerance."""
        return self._tolerance

    @property
    def value(self) -> float:
        """Return the locality of two points equal within the tolerance."""
        return self._value

    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return :attr:`value` when the pair is equal within tolerance, else ``0.0``.

        Args:
            point1: First point.
            point2: Second point with the same shape.

        Returns:
            :attr:`value` when the Euclidean distance is at most
            :attr:`tolerance`, ``0.0`` otherwise (also for non-finite
            differences).
        """
        squared_distance = sum(
            component * component for component in _iter_components(point1 - point2)
        )
        distance = sqrt(squared_distance)
        return self.value if distance <= self.tolerance else 0.0

    def localities(self, point: ndarray, references: ndarray) -> ndarray:
        """Return delta localities of ``point`` against every reference row (vectorized).

        Args:
            point: Point of dimension ``d`` (flattened when multi-dimensional).
            references: ``(n, d)`` matrix of reference rows.

        Returns:
            Float array of shape ``(n,)`` with :attr:`value` for the rows
            within :attr:`tolerance` (Euclidean distance) and ``0.0``
            otherwise.

        Raises:
            ValueError: If ``references`` cannot be read as rows of ``d``
                values.
        """
        first = coerce_point(point)
        matrix = coerce_reference_matrix(references, first.size)
        with np.errstate(invalid="ignore"):
            distances = np.sqrt(np.sum((matrix - first) ** 2, axis=1))
            within = distances <= self.tolerance
        return np.where(within, float(self.value), 0.0)

    def max_locality(self) -> float:
        """Return the maximum locality value for this implementation.

        Returns:
            The configured :attr:`value`.
        """
        return self.value


def _iter_components(value: object) -> Iterator[float]:
    """Yield scalar components from a nested numeric structure."""
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        for item in value:
            yield from _iter_components(item)
        return

    yield float(cast(SupportsFloat, value))
