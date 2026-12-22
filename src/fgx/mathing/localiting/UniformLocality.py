"""Uniform locality implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix
from fgx.mathing.localiting.Locality import Locality

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class UniformLocality(Locality):
    """Return a constant locality value for every pair of points.

    This implementation ignores the geometric distance between the input points
    and always returns the configured constant. With the default ``1.0`` every
    instance gets the same weight, which turns the l-PDP (paper Eq. (7)) into
    the plain PDP (paper Eq. (2)).
    """

    def __init__(self, value: float = 1.0) -> None:
        """Initialize the uniform locality value.

        Args:
            value: Constant locality returned for any pair of points. It must
                lie in the closed interval ``[0.0, 1.0]``.

        Raises:
            ValueError: If ``value`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= value <= 1.0:
            raise ValueError("value must be within [0, 1]")

        self._value = value

    @property
    def value(self) -> float:
        """Return the configured locality value."""
        return self._value

    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return the configured locality value for the given pair of points.

        Args:
            point1: First point (ignored).
            point2: Second point (ignored).

        Returns:
            The configured constant.
        """
        return self.value

    def localities(self, point: ndarray, references: ndarray) -> ndarray:
        """Return the configured value once per reference row (vectorized).

        Args:
            point: Point of dimension ``d``.
            references: ``(n, d)`` matrix of reference rows.

        Returns:
            Float array of shape ``(n,)`` filled with :attr:`value`.

        Raises:
            ValueError: If ``references`` cannot be read as rows of ``d``
                values.
        """
        first = coerce_point(point)
        matrix = coerce_reference_matrix(references, first.size)
        return np.full(matrix.shape[0], float(self.value), dtype=float)

    def max_locality(self) -> float:
        """Return the maximum locality value for this implementation.

        Returns:
            The configured constant.
        """
        return self.value

    def min_locality(self) -> float:
        """Return the minimum locality value for this implementation.

        Returns:
            The configured constant.
        """
        return self.value
