"""N-dimensional product grid backed by ordered one-dimensional axis arrays."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
from numpy import ndarray


class Grid:
    """Ordered collection of one-dimensional axis arrays forming a product grid.

    Each axis is identified by a key. Keys default to ``0, 1, ..., N-1`` when
    the grid is constructed from a plain list; any hashable value may be used
    when the grid is constructed from a dict.

    Args:
        axes: Either a list of 1-D :class:`~numpy.ndarray` objects (integer
            keys ``0 .. N-1`` are assigned automatically) or a dict mapping
            hashable keys to 1-D arrays.  Insertion order is preserved in both
            cases.

    Raises:
        ValueError: If any axis is not one-dimensional or if ``axes`` is empty.
    """

    def __init__(self, axes: list[ndarray] | dict[Hashable, ndarray]) -> None:
        """Initialize the grid from its axes (see the class docstring).

        Args:
            axes: List of 1-D arrays (integer keys) or dict of key -> 1-D array.

        Raises:
            TypeError: If ``axes`` is neither a list nor a dict.
            ValueError: If ``axes`` is empty or an axis is not one-dimensional.
        """
        if isinstance(axes, dict):
            items = list(axes.items())
        elif isinstance(axes, list):
            items = list(enumerate(axes))
        else:
            raise TypeError(f"axes must be a list or dict, got {type(axes)}")

        if not items:
            raise ValueError("axes must not be empty")

        self._axes: dict[Hashable, ndarray] = {}
        for key, arr in items:
            arr = np.asarray(arr)
            if arr.ndim != 1:
                raise ValueError(f"Each axis must be 1-D; axis '{key}' has shape {arr.shape}")
            self._axes[key] = arr

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def dim(self) -> int:
        """Return the number of dimensions (axes).

        Returns:
            Number of axes in the grid.
        """
        return len(self._axes)

    def shape(self) -> tuple[int, ...]:
        """Return the number of points along each axis.

        Returns:
            Tuple of axis lengths in key order.
        """
        return tuple(len(ax) for ax in self._axes.values())

    def keys(self) -> tuple[Hashable, ...]:
        """Return the dimension keys in insertion order.

        Returns:
            Tuple of keys.
        """
        return tuple(self._axes.keys())

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, *keys: Hashable) -> ndarray | tuple[ndarray, ...]:
        """Return the axis array(s) for the given key(s).

        Args:
            *keys: One or more dimension keys.

        Returns:
            The 1-D array for a single key, or a tuple of arrays for multiple
            keys.

        Raises:
            KeyError: If any key is not found.
        """
        arrays = tuple(self._axes[k] for k in keys)
        return arrays[0] if len(arrays) == 1 else arrays

    def __getitem__(self, key: Hashable) -> ndarray:
        """Return the axis array for a single dimension key.

        Equivalent to :meth:`get` with a single argument.

        Args:
            key: Dimension key (integer index or named key).

        Returns:
            The 1-D axis array for that dimension.

        Raises:
            KeyError: If the key is not found.
        """
        return self._axes[key]

    def point(self, *indices: int) -> tuple[Any, ...]:
        """Return the coordinate tuple at the given per-axis integer indices.

        Args:
            *indices: One integer index per dimension, in key order.

        Returns:
            Tuple of coordinate values ``(axis_0[i_0], axis_1[i_1], ...)``.

        Raises:
            ValueError: If the number of indices does not match :meth:`dim`.
            IndexError: If any index is out of bounds for its axis.
        """
        if len(indices) != self.dim():
            raise ValueError(f"Expected {self.dim()} indices, got {len(indices)}")
        result = []
        for idx, (key, ax) in zip(indices, self._axes.items(), strict=False):
            if idx < -len(ax) or idx >= len(ax):
                raise IndexError(
                    f"Index {idx} out of bounds for axis '{key}' with length {len(ax)}"
                )
            result.append(ax[idx].item() if hasattr(ax[idx], "item") else ax[idx])
        return tuple(result)
