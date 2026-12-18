"""Main explanation result object for predictions and locality weights."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import cast

import numpy as np

from fgx.mathing.dataholding import Grid, HyperPlane
from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.sampling import WeightedHistogramDistribution, WeightedKDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, NormalizedGaussianKernel
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality


class FGXplanation:
    """Bundle grid-aligned predictions and locality weights.

    Predictions and localities must share the same backing grid so that every
    multi-index refers to the same virtual point: cell ``(x_S, i)`` holds the
    ICE prediction ``f(x_S, x_C^(i))`` and its weight ``K(x_S, x_S^(i))``, the
    two factors of the l-PDP estimator (paper Eq. (7)).
    """

    def __init__(self, predictions: HyperPlane, localities: HyperPlane) -> None:
        """Initialize the explanation result object.

        Args:
            predictions: Grid-aligned model predictions.
            localities: Grid-aligned locality weights for the same virtual
                points as ``predictions``.

        Raises:
            ValueError: If ``predictions`` and ``localities`` do not share the
                same backing grid instance.
        """
        if predictions.grid() is not localities.grid():
            raise ValueError("predictions and localities must share the same grid")
        self.predictions = predictions
        self.localities = localities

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
        prediction_values = self.predictions._values[..., n]
        locality_values = self.localities._values[..., n]
        return FGXplanation(
            predictions=HyperPlane(new_grid, prediction_values),
            localities=HyperPlane(new_grid, locality_values),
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
            localities of this explanation.

        Raises:
            KeyError: If ``c`` is not a known class name.
            IndexError: If ``c`` is an out-of-range class position.
        """
        values = self.predictions._values
        selected_key = _resolve_class_key(c, values.flat[0]) if values.size else None
        if selected_key is not None:
            extracted = [cast(dict[str, object], cell)[selected_key] for cell in values.reshape(-1)]
            values = _as_value_array(extracted).reshape(values.shape)

        return FGXplanation(
            predictions=HyperPlane(self.predictions.grid(), values),
            localities=self.localities,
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
        new_grid = _grid_without_last_axis(self.localities.grid())
        values = np.sum(np.asarray(self.localities._values, dtype=float), axis=-1)
        return HyperPlane(new_grid, values)

    def distributions(self, distribution_type: type[Distribution] | str) -> HyperPlane:
        """Convert weighted dataset-axis slices into distributions.

        Each grid point ``x_S`` becomes the locality-weighted distribution of
        its ICE predictions ``f(x_S, x_C^(i))`` (the response distribution
        ``Y_{x_S}`` of paper Eq. (1)).

        Args:
            distribution_type: ``"weighted_histogram"`` (alias
                ``"histogram"``) or ``"weighted_kde"`` (alias ``"kde"``), or the
                matching distribution class.

        Returns:
            A hyperplane over the study-feature axes holding one distribution
            per grid point (a dictionary of distributions per class for
            classification).

        Raises:
            ValueError: If ``distribution_type`` is not supported, or the grid
                has no study-feature axis.
        """
        new_grid = _grid_without_last_axis(self.predictions.grid())
        values = np.empty(new_grid.shape(), dtype=object)

        for indices in np.ndindex(new_grid.shape()):
            prediction_slice = list(self.predictions._values[indices])
            locality_slice = np.asarray(self.localities._values[indices], dtype=float)
            values[indices] = _distribution_from_slice(
                prediction_slice,
                locality_slice,
                distribution_type,
            )

        return HyperPlane(new_grid, values)


def _grid_without_last_axis(grid: Grid) -> Grid:
    """Return a grid without its trailing dataset-index axis."""
    keys = grid.keys()[:-1]
    if not keys:
        raise ValueError("the grid has no study-feature axis")
    axes: dict[Hashable, np.ndarray] = {key: grid[key] for key in keys}
    return Grid(axes)


def _resolve_class_key(class_identifier: str | int, sample_value: object) -> str | None:
    """Return the class key to select from prediction cells."""
    if isinstance(sample_value, dict):
        prediction_mapping = cast(dict[str, object], sample_value)
        keys = list(prediction_mapping.keys())
        if isinstance(class_identifier, int):
            return keys[class_identifier]
        if class_identifier not in prediction_mapping:
            raise KeyError(class_identifier)
        return class_identifier

    if class_identifier in (0, "target"):
        return None
    raise KeyError(class_identifier)


def _as_value_array(values: list[object]) -> np.ndarray:
    """Return ``values`` as a float array, or an object array if not numeric."""
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        array = np.empty(len(values), dtype=object)
        array[:] = values
        return array


def _distribution_from_slice(
    prediction_slice: Sequence[object],
    locality_slice: np.ndarray,
    distribution_type: type[Distribution] | str,
) -> object:
    """Build one weighted distribution object for a dataset-axis slice."""
    if isinstance(prediction_slice[0], dict):
        first_prediction = cast(dict[str, object], prediction_slice[0])
        sample_keys = list(first_prediction.keys())
        return {
            key: _build_distribution(
                np.asarray(
                    [cast(dict[str, object], prediction)[key] for prediction in prediction_slice],
                    dtype=float,
                ),
                locality_slice,
                distribution_type,
            )
            for key in sample_keys
        }

    return _build_distribution(
        np.asarray(prediction_slice, dtype=float),
        locality_slice,
        distribution_type,
    )


def _build_distribution(
    samples: np.ndarray,
    weights: np.ndarray,
    distribution_type: type[Distribution] | str,
) -> Distribution:
    """Build a weighted distribution for one sample slice."""
    sample_matrix = _sample_matrix(samples)
    if distribution_type in ("weighted_histogram", "histogram", WeightedHistogramDistribution):
        return WeightedHistogramDistribution(
            samples=sample_matrix,
            locality=_histogram_locality(sample_matrix),
            weights=weights,
        )
    if distribution_type in ("weighted_kde", "kde", WeightedKDEDistribution):
        return WeightedKDEDistribution(
            samples=sample_matrix,
            kernel=_kernel_for_samples(sample_matrix),
            weights=weights,
        )
    raise ValueError(f"Unsupported distribution type: {distribution_type!r}")


def _sample_matrix(samples: np.ndarray) -> np.ndarray:
    """Return samples as a two-dimensional sample matrix."""
    matrix = np.asarray(samples, dtype=float)
    if matrix.ndim == 1:
        return matrix.reshape(-1, 1)
    return matrix


def _histogram_locality(samples: np.ndarray) -> MarginalLocality:
    """Return a marginal locality with Silverman-width bins covering the samples.

    Multiple equal-width bins per dimension (sized by Silverman's rule) make the
    resulting histogram density informative; :meth:`BinLimits.from_silverman`
    gives a constant dimension the single bin ``[v - 0.5, v + 0.5]``. A single
    sample gets that single bin in every dimension. ``limits="last"`` clamps
    out-of-range values so every stored sample maps to a bin.
    """
    if samples.shape[0] < 2:
        limits_per_dim = [np.array([value - 0.5, value + 0.5]) for value in samples[0]]
        return MarginalLocality(bin_limits=limits_per_dim, limits="last")
    return MarginalLocality.from_bin_limits(BinLimits.from_silverman(samples), limits="last")


def _kernel_for_samples(samples: np.ndarray) -> NormalizedGaussianKernel:
    """Return a normalized Gaussian kernel that can evaluate the provided samples.

    The kernel is normalized (integrates to 1) because it backs a
    :class:`KDEDistribution` density rather than a local-PDP weighting. Its
    bandwidth is Silverman's (a constant dimension gets the width ``1.0``);
    a single sample gets the width ``1.0`` in every dimension.
    """
    if samples.shape[0] < 2:
        return NormalizedGaussianKernel(Bandwidth.from_widths(np.ones(samples.shape[1])))
    return NormalizedGaussianKernel(Bandwidth.from_silverman(samples))
