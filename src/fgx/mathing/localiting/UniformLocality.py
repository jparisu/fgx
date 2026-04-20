"""Uniform locality implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fgx.mathing.localiting.Locality import Locality

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class UniformLocality(Locality):
    """Return a constant locality value for every pair of points.

    This implementation ignores the geometric distance between the input points
    and always returns the configured constant.
    """

    def __init__(self, value: float = 1.0) -> None:
        """Initialize the uniform locality value.

        Args:
            value: Constant locality returned for any pair of points. It must
                lie in the closed interval ``[0.0, 1.0]``.
        """
        if not 0.0 <= value <= 1.0:
            raise ValueError("value must be within [0, 1]")

        self._value = value

    @property
    def value(self) -> float:
        """Return the configured locality value."""
        return self._value

    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return the configured locality value for the given pair of points."""
        return self.value

    def max_locality(self) -> float:
        """Return the maximum locality value for this implementation."""
        return self.value

    def min_locality(self) -> float:
        """Return the minimum locality value for this implementation."""
        return self.value
