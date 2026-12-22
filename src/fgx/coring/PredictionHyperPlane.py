"""Grid-aligned model predictions stored as one array per class."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fgx.mathing.dataholding import Grid, HyperPlane


class PredictionHyperPlane(HyperPlane):
    """Model predictions over a grid, stored as one array per class.

    It is a :class:`HyperPlane` whose cells are dictionaries mapping every
    class name to the prediction of that cell, as
    :meth:`ExplanationConfiguration.get_grid_predictions` documents. The
    dictionaries are only built the first time a cell is read;
    :meth:`class_values` gives the predictions of one class without them.
    """

    def __init__(self, grid: Grid, class_values: Mapping[str, np.ndarray]) -> None:
        """Initialize the predictions.

        Args:
            grid: Backing coordinate grid.
            class_values: One prediction array per class name, in model output
                order, each with one value per grid cell in row-major order.

        Raises:
            ValueError: If the predictions of a class do not have one value per
                grid cell.
        """
        shape = grid.shape()
        size = int(np.prod(shape))
        arrays: dict[str, np.ndarray] = {}
        for class_name, values in class_values.items():
            array = np.asarray(values)
            if array.size != size:
                raise ValueError(
                    f"Predictions for class '{class_name}' have size {array.size}, expected {size}"
                )
            array = array.reshape(shape)
            array.setflags(write=False)
            arrays[class_name] = array
        self._grid = grid
        self._class_values = arrays
        self._cells: np.ndarray | None = None

    @property
    def _values(self) -> np.ndarray:
        """Return the ``{class_name: prediction}`` cells, built on first access."""
        if self._cells is None:
            self._cells = _dictionary_cells(self._class_values, self._grid.shape())
        return self._cells

    @_values.setter
    def _values(self, values: np.ndarray) -> None:
        """Reject new cells: they are derived from the class arrays."""
        raise AttributeError("the cells of a PredictionHyperPlane cannot be replaced")

    def class_names(self) -> list[str]:
        """Return the class names in model output order.

        Returns:
            The keys of every cell dictionary.
        """
        return list(self._class_values)

    def class_values(self, class_name: str) -> np.ndarray:
        """Return the predictions of one class.

        Args:
            class_name: A name of :meth:`class_names`.

        Returns:
            A read-only array shaped like the grid, with the model's dtype.

        Raises:
            KeyError: If ``class_name`` is not a class.
        """
        return self._class_values[class_name]


def _dictionary_cells(class_values: dict[str, np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    """Return an object array of ``{class_name: Python scalar}`` dictionaries."""
    class_names = list(class_values)
    columns = [_to_python_list(values.reshape(-1)) for values in class_values.values()]
    cells = np.empty(int(np.prod(shape)), dtype=object)
    rows = zip(*columns, strict=True)
    cells[:] = [dict(zip(class_names, row, strict=True)) for row in rows]
    return cells.reshape(shape)


def _to_python_list(values: np.ndarray) -> list[object]:
    """Return ``values`` as a list of Python scalars (``item()`` where available)."""
    if values.dtype != object:
        return list(values.tolist())
    return [_to_python_scalar(value) for value in values]


def _to_python_scalar(value: object) -> object:
    """Return a Python scalar when the value exposes ``item()``."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return value
    return value
