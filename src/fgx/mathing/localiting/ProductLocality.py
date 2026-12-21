"""Product of localities that each compare one block of the point."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_point, coerce_reference_matrix
from fgx.mathing.localiting.Locality import Locality

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class ProductLocality(Locality):
    """Multiply localities that each compare one block of the point.

    The point is split into consecutive blocks, one per factor: factor ``k``
    compares the ``dimensions[k]`` components that follow the blocks before
    it, and the locality of two points is the product of the factors::

        L(x, y) = L_1(x_1, y_1) * L_2(x_2, y_2) * ...

    This is the product kernel of paper Eq. (6) when every factor is a
    one-dimensional kernel. Factors may be of any kind and size, so a
    multivariate kernel on two features can be combined with an
    Aitchison-Aitken factor on a categorical one.
    """

    def __init__(
        self, factors: Sequence[Locality], dimensions: Sequence[int] | None = None
    ) -> None:
        """Initialize the product locality.

        Args:
            factors: Localities to multiply, in the order of their blocks.
            dimensions: Number of components of each block, one per factor.
                ``None`` (default) takes each factor's
                :attr:`~fgx.mathing.localiting.Locality.Locality.dimension`,
                which must then be known.

        Raises:
            TypeError: If a factor is not a :class:`Locality` or a size is not
                an integer.
            ValueError: If ``factors`` is empty, ``dimensions`` does not have
                one positive size per factor, a size differs from the factor's
                own dimension, or ``dimensions`` is ``None`` and a factor
                accepts any dimension.
        """
        factor_list = list(factors)
        if not factor_list:
            raise ValueError("factors must not be empty")
        for factor in factor_list:
            if not isinstance(factor, Locality):
                raise TypeError(f"every factor must be a Locality, got {type(factor).__name__}")
        sizes = _block_sizes(factor_list, dimensions)
        offsets = np.cumsum([0, *sizes])
        self._factors = tuple(factor_list)
        self._dimensions = tuple(sizes)
        self._blocks = tuple(
            slice(int(start), int(stop))
            for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
        )

    @property
    def factors(self) -> tuple[Locality, ...]:
        """Return the multiplied localities, in the order of their blocks."""
        return self._factors

    @property
    def dimensions(self) -> tuple[int, ...]:
        """Return the number of components of each block."""
        return self._dimensions

    @property
    def dimension(self) -> int:
        """Return the point dimension: the sum of the block sizes."""
        return sum(self._dimensions)

    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return the product of the factors, each on its own block.

        Args:
            point1: First point of dimension :attr:`dimension`.
            point2: Second point of dimension :attr:`dimension`.

        Returns:
            The product of the factor localities.

        Raises:
            ValueError: If the points differ in shape or do not have
                :attr:`dimension` components.
        """
        first = coerce_point(point1)
        second = coerce_point(point2)
        if first.shape != second.shape:
            raise ValueError("points must share the same shape")
        self._check_size(first)
        value = 1.0
        for factor, block in zip(self._factors, self._blocks, strict=True):
            value *= float(factor.locality(first[block], second[block]))
        return value

    def localities(self, point: ndarray, references: ndarray) -> ndarray:
        """Return the product locality of ``point`` against every reference row.

        Args:
            point: Point of dimension :attr:`dimension`.
            references: ``(n, dimension)`` matrix of reference rows.

        Returns:
            Float array of shape ``(n,)``.

        Raises:
            ValueError: If ``point`` does not have :attr:`dimension` components
                or ``references`` cannot be read as rows of that many values.
        """
        first = coerce_point(point)
        self._check_size(first)
        matrix = coerce_reference_matrix(references, first.size)
        values = np.ones(matrix.shape[0], dtype=float)
        for factor, block in zip(self._factors, self._blocks, strict=True):
            values *= np.asarray(factor.localities(first[block], matrix[:, block]), dtype=float)
        return values

    def max_locality(self) -> float:
        """Return the product of the factor maxima.

        Returns:
            The locality of two identical points.
        """
        return float(np.prod([factor.max_locality() for factor in self._factors]))

    def min_locality(self) -> float:
        """Return the product of the factor minima.

        Returns:
            The lowest locality the product can return.
        """
        return float(np.prod([factor.min_locality() for factor in self._factors]))

    def _check_size(self, point: np.ndarray) -> None:
        """Raise when ``point`` does not have :attr:`dimension` components."""
        if point.size != self.dimension:
            raise ValueError(
                f"points must have {self.dimension} components (the sum of the block sizes), "
                f"got {point.size}"
            )


def _block_sizes(factors: list[Locality], dimensions: Sequence[int] | None) -> list[int]:
    """Return the validated size of every block."""
    if dimensions is None:
        sizes: list[int] = []
        for factor in factors:
            size = factor.dimension
            if size is None:
                raise ValueError(
                    f"{type(factor).__name__} accepts any dimension: give dimensions explicitly"
                )
            sizes.append(size)
        return sizes
    size_list = list(dimensions)
    if len(size_list) != len(factors):
        raise ValueError("dimensions must have one size per factor")
    sizes = []
    for factor, size in zip(factors, size_list, strict=True):
        if isinstance(size, bool) or not isinstance(size, Integral):
            raise TypeError(f"every size must be an integer, got {size!r}")
        if int(size) < 1:
            raise ValueError(f"every size must be positive, got {size}")
        if factor.dimension is not None and factor.dimension != int(size):
            raise ValueError(
                f"{type(factor).__name__} is defined over {factor.dimension} dimension(s), "
                f"but its block has {size}"
            )
        sizes.append(int(size))
    return sizes
