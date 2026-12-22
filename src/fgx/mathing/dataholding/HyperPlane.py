"""N-dimensional evaluation surface backed by a Grid and a values array."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Any

import numpy as np
from numpy import ndarray

from fgx.mathing.dataholding.Grid import Grid


class HyperPlane:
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
        """Initialize the hyperplane (see the class docstring).

        Args:
            grid: Backing coordinate grid.
            values: Array of values with ``values.shape == grid.shape()``.

        Raises:
            ValueError: If ``values.shape`` does not match ``grid.shape()``.
        """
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
    def from_function(cls, grid: Grid, f: Callable[..., Any]) -> HyperPlane:
        """Build a :class:`HyperPlane` by evaluating ``f`` at every grid point.

        ``f`` is called as ``f(*coords)`` for each point returned by
        :meth:`Grid.point`.  The results are stored as the values array.

        Args:
            grid: Coordinate grid that defines the evaluation points.
            f: Callable that accepts one coordinate value per dimension and
                returns the value to store at that point.

        Returns:
            A new :class:`HyperPlane` with values populated from ``f``.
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

    def values(self) -> ndarray:
        """Return the values at every grid point, as an array of :meth:`shape`.

        Entry ``[j_1, ..., j_k]`` is the value at the point made of the
        ``j``-th coordinate of each grid axis. ``numpy.asarray(hyperplane)``
        gives the same array.

        Returns:
            A read-only view of the values: copy it to change it.
        """
        view = self._values.view()
        view.flags.writeable = False
        return view

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> ndarray:
        """Return the values for :func:`numpy.asarray` and other NumPy functions.

        Args:
            dtype: Optional dtype of the result.
            copy: ``True`` to always copy, ``None`` to copy only when needed;
                ``False`` is accepted when no copy is needed.

        Returns:
            The values array.
        """
        if copy:
            return np.array(self._values, dtype=dtype, copy=True)
        return np.asarray(self._values, dtype=dtype)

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

    def reduce(self, key: Hashable, statistic: str) -> HyperPlane:
        """Return a new :class:`HyperPlane` with one axis collapsed by a statistic.

        The named axis is removed from the backing grid and the values are
        reduced along that axis using the requested statistic.

        Supported statistics: ``"sum"``, ``"mean"``, ``"median"``, ``"max"``,
        ``"min"``.

        Args:
            key: The grid key identifying the axis to reduce.
            statistic: Name of the reduction statistic.

        Returns:
            A new :class:`HyperPlane` whose grid contains all axes except
            *key* and whose values are the result of applying *statistic*
            along the removed axis.

        Raises:
            KeyError: If *key* is not present in the grid.
            ValueError: If *statistic* is not one of the supported names.
        """
        _STATISTICS: dict[str, Any] = {
            "sum": np.sum,
            "mean": np.mean,
            "median": np.median,
            "max": np.max,
            "min": np.min,
        }

        keys = self._grid.keys()
        if key not in keys:
            raise KeyError(f"Key '{key}' not found in grid; available keys: {list(keys)}")
        if statistic not in _STATISTICS:
            raise ValueError(
                f"Unsupported statistic '{statistic}'; choose from {list(_STATISTICS)}"
            )

        axis_index = keys.index(key)
        reduced_values = _STATISTICS[statistic](self._values, axis=axis_index)

        remaining_axes = {k: self._grid[k] for k in keys if k != key}
        new_grid = Grid(remaining_axes)
        return HyperPlane(new_grid, reduced_values)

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
