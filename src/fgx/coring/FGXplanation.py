"""Main explanation result object: predictions and locality weights."""

from __future__ import annotations

from collections.abc import Hashable
from operator import index as as_index
from operator import itemgetter
from types import EllipsisType
from typing import cast

import numpy as np

from fgx.coring.PredictionHyperPlane import PredictionHyperPlane
from fgx.mathing.dataholding import Grid, HyperPlane

# NumPy dtype kinds read as floats without going through Python scalars:
# booleans, signed and unsigned integers, and floats.
_NUMERIC_KINDS = "biuf"


class FGXplanation:
    """Bundle grid-aligned predictions and locality weights.

    Predictions and weights must share the same backing grid so that every
    multi-index refers to the same virtual point: cell ``(x_S, i)`` holds the
    ICE prediction ``f(x_S, x_C^(i))`` and its locality weight
    ``K(x_S, x_S^(i))``, the two factors of the l-PDP estimator (paper
    Eq. (7)).
    """

    def __init__(self, predictions: HyperPlane, weights: HyperPlane) -> None:
        """Initialize the explanation result object.

        Args:
            predictions: Grid-aligned model predictions.
            weights: Grid-aligned locality weights for the same virtual points
                as ``predictions``.

        Raises:
            ValueError: If ``predictions`` and ``weights`` do not share the
                same backing grid instance.
        """
        if predictions.grid() is not weights.grid():
            raise ValueError("predictions and weights must share the same grid")
        self.predictions = predictions
        self.weights = weights

    def for_point(self, n: int) -> FGXplanation:
        """Return a view restricted to one dataset-index point.

        Args:
            n: Position of the reference instance (negative values count from
                the end).

        Returns:
            The explanation of instance ``n`` alone (its ICE curve and
            weights), without the dataset-index axis.

        Raises:
            IndexError: If ``n`` is out of bounds.
            ValueError: If the grid has no study-feature axis.
        """
        dataset_axis_length = self.predictions.shape()[-1]
        if n < -dataset_axis_length or n >= dataset_axis_length:
            raise IndexError("point index out of bounds")

        new_grid = _grid_without_last_axis(self.predictions.grid())
        weight_values = self.weights._values[..., n]
        return FGXplanation(
            predictions=_selected_predictions(self.predictions, new_grid, (..., n)),
            weights=HyperPlane(new_grid, weight_values),
        )

    def for_grid_point(self, index: int | tuple[int, ...]) -> FGXplanation:
        """Return a view restricted to one study-grid point.

        The view keeps, for the grid point ``x_S``, the ICE prediction
        ``f(x_S, x_C^(i))`` and the locality weight ``K(x_S, x_S^(i))`` of
        every instance ``i``: the weighted samples of the response
        distribution ``Y_{x_S}`` (paper Eq. (1)).

        Args:
            index: Position of the point on the study grid: an integer when
                the explanation studies one feature, otherwise a tuple with
                one position per study-feature axis, in grid order. Negative
                positions count from the end.

        Returns:
            The explanation of the grid point alone, over the dataset-index
            axis only.

        Raises:
            TypeError: If a position is not an integer.
            ValueError: If the grid has no study-feature axis, or ``index``
                does not give one position per study-feature axis.
            IndexError: If a position is out of bounds.
        """
        grid = self.predictions.grid()
        position = _grid_position(index, _grid_without_last_axis(grid).shape())
        dataset_key = grid.keys()[-1]
        new_grid = Grid({dataset_key: grid[dataset_key]})
        return FGXplanation(
            predictions=_selected_predictions(self.predictions, new_grid, position),
            weights=HyperPlane(new_grid, self.weights._values[position]),
        )

    def for_class(self, c: str | int) -> FGXplanation:
        """Return a view restricted to one prediction class.

        Each cell keeps only the prediction of class ``c``: for
        classification ``f_{c_k}``, the probability of class ``c_k`` (paper
        Eq. (8)); for regression the single ``"target"`` output. When the cells
        hold a single value already (a class was selected before), only ``0``
        and ``"target"`` are accepted and the predictions are kept as they are.

        Args:
            c: Class name, or its position in the class order.

        Returns:
            An explanation whose predictions hold one value per cell (a float
            array when every value is numeric) and that shares the
            weights of this explanation.

        Raises:
            KeyError: If ``c`` is not a known class name.
            IndexError: If ``c`` is an out-of-range class position.
        """
        return FGXplanation(
            predictions=HyperPlane(
                self.predictions.grid(), _class_predictions(self.predictions, c)
            ),
            weights=self.weights,
        )

    def normalization_factor(self) -> HyperPlane:
        """Return the summed locality weight of every grid point.

        This is the paper's normalization factor
        ``K_{x_S} = sum_i K_HS(x_S, x_S^(i)) ~= N p(x_S)`` (the denominator of
        the l-PDP, paper Eq. (7)): the locality weights summed over the
        dataset-index axis. With the built-in ``"kernel"`` locality it is in
        the paper's units.

        Returns:
            A hyperplane over the study-feature axes (the grid without its
            dataset-index axis).

        Raises:
            ValueError: If the grid has no study-feature axis (only the
                dataset-index axis).
        """
        new_grid = _grid_without_last_axis(self.weights.grid())
        values = np.sum(np.asarray(self.weights._values, dtype=float), axis=-1)
        return HyperPlane(new_grid, values)


def _grid_without_last_axis(grid: Grid) -> Grid:
    """Return a grid without its trailing dataset-index axis."""
    keys = grid.keys()[:-1]
    if not keys:
        raise ValueError("the grid has no study-feature axis")
    axes: dict[Hashable, np.ndarray] = {key: grid[key] for key in keys}
    return Grid(axes)


def _grid_position(index: int | tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return ``index`` as one in-bounds position per study-feature axis of ``shape``."""
    positions = index if isinstance(index, tuple) else (index,)
    if len(positions) != len(shape):
        raise ValueError(
            f"index must give one position per study-feature axis ({len(shape)}); got {index!r}"
        )
    resolved = tuple(as_index(position) for position in positions)
    for position, length in zip(resolved, shape, strict=True):
        if position < -length or position >= length:
            raise IndexError("grid point index out of bounds")
    return resolved


def _selected_predictions(
    predictions: HyperPlane, grid: Grid, selection: tuple[int | EllipsisType, ...]
) -> HyperPlane:
    """Return the predictions selected by the NumPy index ``selection``, over ``grid``."""
    if isinstance(predictions, PredictionHyperPlane):
        return PredictionHyperPlane(
            grid,
            {name: predictions.class_values(name)[selection] for name in predictions.class_names()},
        )
    return HyperPlane(grid, predictions._values[selection])


def _class_predictions(predictions: HyperPlane, class_identifier: str | int) -> np.ndarray:
    """Return one prediction of class ``class_identifier`` per cell."""
    class_arrays = _numeric_class_arrays(predictions)
    if class_arrays is not None:
        key = _class_key(class_identifier, list(class_arrays))
        return class_arrays[key].astype(float)

    values = predictions._values
    selected_key = _resolve_class_key(class_identifier, values.flat[0]) if values.size else None
    if selected_key is None:
        return values
    extracted: list[object] = list(map(itemgetter(selected_key), values.reshape(-1)))
    return _as_value_array(extracted).reshape(values.shape)


def _numeric_class_arrays(predictions: HyperPlane) -> dict[str, np.ndarray] | None:
    """Return the per-class arrays of numeric, non-empty :class:`PredictionHyperPlane` cells.

    Other predictions return ``None`` and are read cell by cell.
    """
    if not isinstance(predictions, PredictionHyperPlane) or 0 in predictions.shape():
        return None
    arrays = {name: predictions.class_values(name) for name in predictions.class_names()}
    if all(array.dtype.kind in _NUMERIC_KINDS for array in arrays.values()):
        return arrays
    return None


def _resolve_class_key(class_identifier: str | int, sample_value: object) -> str | None:
    """Return the class key to select from prediction cells."""
    if isinstance(sample_value, dict):
        return _class_key(class_identifier, list(cast(dict[str, object], sample_value)))

    if class_identifier in (0, "target"):
        return None
    raise KeyError(class_identifier)


def _class_key(class_identifier: str | int, class_names: list[str]) -> str:
    """Return the class name of a class name or position."""
    if isinstance(class_identifier, int):
        return class_names[class_identifier]
    if class_identifier not in class_names:
        raise KeyError(class_identifier)
    return class_identifier


def _as_value_array(values: list[object]) -> np.ndarray:
    """Return ``values`` as a float array, or an object array if not numeric."""
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        array = np.empty(len(values), dtype=object)
        array[:] = values
        return array
