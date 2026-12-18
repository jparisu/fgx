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
    """Return unit locality when two points are equal within a tolerance.

    The comparison uses the Euclidean norm of the element-wise difference
    between both points.
    """

    def __init__(self, tolerance: float = 0.0) -> None:
        """Initialize the equality tolerance.

        Args:
            tolerance: Maximum Euclidean distance for which two points are
                still considered identical. It must be non-negative.

        Raises:
            ValueError: If ``tolerance`` is negative.
        """
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")

        self._tolerance = tolerance

    @property
    def tolerance(self) -> float:
        """Return the configured tolerance."""
        return self._tolerance

    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return ``1.0`` when the pair is equal within tolerance, else ``0.0``.

        Args:
            point1: First point.
            point2: Second point with the same shape.

        Returns:
            ``1.0`` when the Euclidean distance is at most :attr:`tolerance`,
            ``0.0`` otherwise (also for non-finite differences).
        """
        squared_distance = sum(
            component * component for component in _iter_components(point1 - point2)
        )
        distance = sqrt(squared_distance)
        return 1.0 if distance <= self.tolerance else 0.0

    def localities(self, point: ndarray, references: ndarray) -> ndarray:
        """Return delta localities of ``point`` against every reference row (vectorized).

        Args:
            point: Point of dimension ``d`` (flattened when multi-dimensional).
            references: ``(n, d)`` matrix of reference rows.

        Returns:
            Float array of shape ``(n,)`` with ``1.0`` for the rows within
            :attr:`tolerance` (Euclidean distance) and ``0.0`` otherwise.

        Raises:
            ValueError: If ``references`` cannot be read as rows of ``d``
                values.
        """
        first = coerce_point(point)
        matrix = coerce_reference_matrix(references, first.size)
        with np.errstate(invalid="ignore"):
            distances = np.sqrt(np.sum((matrix - first) ** 2, axis=1))
            within = distances <= self.tolerance
        return within.astype(float)

    def max_locality(self) -> float:
        """Return the maximum locality value for this implementation.

        Returns:
            ``1.0``.
        """
        return 1.0


def _iter_components(value: object) -> Iterator[float]:
    """Yield scalar components from a nested numeric structure."""
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        for item in value:
            yield from _iter_components(item)
        return

    yield float(cast(SupportsFloat, value))
