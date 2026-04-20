"""Abstract interface for locality computations between pairs of points."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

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

    @abstractmethod
    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return the locality value between ``point1`` and ``point2``.

        Args:
            point1: First point represented as a NumPy array.
            point2: Second point represented as a NumPy array.

        Returns:
            A floating locality score for the pair of points.
        """

    def apply(self, point1: ndarray, point2: ndarray) -> float:
        """Alias for :meth:`locality`."""
        return self.locality(point1, point2)

    def __call__(self, point1: ndarray, point2: ndarray) -> float:
        """Alias for :meth:`locality`."""
        return self.locality(point1, point2)

    @abstractmethod
    def max_locality(self) -> float:
        """Return the maximum possible locality value for the implementation."""

    def min_locality(self) -> float:
        """Return the minimum possible locality value.

        Subclasses may override this when their minimum supported value differs
        from the default lower bound of ``0.0``.
        """
        return 0.0
