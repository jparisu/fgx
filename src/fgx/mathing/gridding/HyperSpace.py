"""N-dimensional evaluation surface backed by a Grid and a values array."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy import ndarray

from fgx.mathing.gridding.Grid import Grid


class HyperSpace:
    """Values defined at every point of a :class:`Grid`.

    Associates a scalar or array value with each point in a product grid,
    forming an N-dimensional evaluation surface.

    Args:
        grid: Backing coordinate grid.
        values: N-dimensional array of values; ``values.shape`` must equal
            ``grid.shape()``.

    Raises:
        ValueError: If ``values.shape`` does not match ``grid.shape()``.
    """

    def __init__(self, grid: Grid, values: ndarray) -> None:
        values = np.asarray(values)
        if values.shape != grid.shape():
            raise ValueError(
                f"values.shape {values.shape} does not match grid.shape() {grid.shape()}"
            )
        self._grid = grid
        self._values = values

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_function(cls, grid: Grid, f: Callable[..., Any]) -> HyperSpace:
        """Build a :class:`HyperSpace` by evaluating ``f`` at every grid point.

        ``f`` is called as ``f(*coords)`` for each point returned by
        :meth:`Grid.point`.  The results are stored as the values array.

        Args:
            grid: Coordinate grid that defines the evaluation points.
            f: Callable that accepts one coordinate value per dimension and
               returns the value to store at that point.

        Returns:
            A new :class:`HyperSpace` with values populated from ``f``.
        """
        import itertools

        shape = grid.shape()
        values = np.empty(shape, dtype=object)
        for indices in itertools.product(*[range(n) for n in shape]):
            coords = grid.point(*indices)
            values[indices] = f(*coords)
        try:
            values = values.astype(float)
        except (TypeError, ValueError):
            pass
        return cls(grid, values)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def dim(self) -> int:
        """Return the number of dimensions, delegating to the backing grid.

        Returns:
            Number of axes.
        """
        return self._grid.dim()

    def shape(self) -> tuple[int, ...]:
        """Return the shape of the values array, delegating to the backing grid.

        Returns:
            Tuple of axis lengths.
        """
        return self._grid.shape()

    def grid(self) -> Grid:
        """Return the backing :class:`Grid`.

        Returns:
            The coordinate grid.
        """
        return self._grid

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, *indices: int) -> Any:
        """Return the value at the given multi-index position.

        Args:
            *indices: One integer index per dimension, in axis order.

        Returns:
            The value stored at that grid point.

        Raises:
            IndexError: If any index is out of bounds.
        """
        try:
            return self._values[indices]
        except IndexError as exc:
            raise IndexError(f"Index {indices} out of bounds for shape {self.shape()}") from exc

    def __getitem__(self, indices: int | tuple[int, ...]) -> Any:
        """Return the value at a multi-index position using numpy-style syntax.

        Equivalent to :meth:`get` with the index tuple unpacked.  Supports
        ``hs[i]``, ``hs[i, j]``, and ``hs[i, j, k]`` syntax.

        Args:
            indices: An integer or tuple of integers (one per dimension).

        Returns:
            The value at the specified grid point.
        """
        if isinstance(indices, tuple):
            return self.get(*indices)
        return self.get(indices)
