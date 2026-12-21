"""Abstract interface for locality computations between pairs of points."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class Locality(ABC):
    """Define the common contract for locality retrieval between two points.

    Implementations receive two ``ndarray`` instances and return a floating
    locality score where larger values indicate that the points are considered
    closer under the implementation-specific notion of locality.
    """

    @property
    def dimension(self) -> int | None:
        """Return the point dimension the locality is defined over.

        This base implementation returns ``None``: the locality accepts points
        of any dimension (as :class:`~fgx.mathing.localiting.UniformLocality`
        does). Localities built for a fixed number of components, such as a
        kernel with a ``d x d`` bandwidth, return that number.

        Returns:
            The number of components of a point, or ``None`` when any number
            is accepted.
        """
        return None

    @abstractmethod
    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return the locality value between ``point1`` and ``point2``.

        Args:
            point1: First point represented as a NumPy array.
            point2: Second point represented as a NumPy array.

        Returns:
            A floating locality score for the pair of points.
        """

    def localities(self, point: ndarray, references: ndarray) -> ndarray:
        """Return the locality of ``point`` against every reference row.

        Batch counterpart of :meth:`locality`: the result equals
        ``[locality(point, row) for row in references]``. In the l-PDP
        (paper Eq. (7)) these are the weights ``K_HS(x_S, x_S^(i))`` of one
        grid point against every instance.

        This base implementation loops over the rows so every locality is
        correct out of the box; concrete localities override it with a
        vectorized computation.

        Args:
            point: Point of dimension ``d`` (flattened when multi-dimensional).
            references: ``(n, d)`` matrix of reference rows (a one-dimensional
                array is read as consecutive rows of ``d`` values).

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``references`` cannot be read as rows of ``d``
                values.
        """
        first = coerce_point(point)
        matrix = coerce_reference_matrix(references, first.size)
        return np.fromiter(
            (self.locality(first, row) for row in matrix), dtype=float, count=matrix.shape[0]
        )

    def apply(self, point1: ndarray, point2: ndarray) -> float:
        """Alias for :meth:`locality`.

        Args:
            point1: First point.
            point2: Second point.

        Returns:
            The locality value of the pair.
        """
        return self.locality(point1, point2)

    def __call__(self, point1: ndarray, point2: ndarray) -> float:
        """Alias for :meth:`locality`.

        Args:
            point1: First point.
            point2: Second point.

        Returns:
            The locality value of the pair.
        """
        return self.locality(point1, point2)

    @abstractmethod
    def max_locality(self) -> float:
        """Return the maximum possible locality value for the implementation.

        Returns:
            The largest value :meth:`locality` can return.
        """

    def min_locality(self) -> float:
        """Return the minimum possible locality value.

        Subclasses may override this when their minimum supported value differs
        from the default lower bound of ``0.0``.

        Returns:
            The smallest value :meth:`locality` can return.
        """
        return 0.0
