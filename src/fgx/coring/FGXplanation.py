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
    multi-index refers to the same virtual point.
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
        """Return a view restricted to one dataset-index point."""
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
        """Return a view restricted to one prediction class."""
        selected_key = _resolve_class_key(c, self.predictions._values.flat[0])
        values = np.empty(self.predictions.shape(), dtype=object)
        for indices in np.ndindex(self.predictions.shape()):
            prediction = self.predictions._values[indices]
            if selected_key is None:
                values[indices] = prediction
            else:
                values[indices] = prediction[selected_key]

        return FGXplanation(
            predictions=HyperPlane(self.predictions.grid(), values),
            localities=self.localities,
        )

    def distributions(self, distribution_type: type[Distribution] | str) -> HyperPlane:
        """Convert weighted dataset-axis slices into distributions."""
        new_grid = _grid_without_last_axis(self.predictions.grid())
        values = np.empty(new_grid.shape(), dtype=object)
        dataset_axis_length = self.predictions.shape()[-1]

        for indices in np.ndindex(new_grid.shape()):
            prediction_slice = [
                self.predictions._values[indices + (dataset_index,)]
                for dataset_index in range(dataset_axis_length)
            ]
            locality_slice = np.asarray(
                [
                    self.localities._values[indices + (dataset_index,)]
                    for dataset_index in range(dataset_axis_length)
                ],
                dtype=float,
            )
            values[indices] = _distribution_from_slice(
                prediction_slice,
                locality_slice,
                distribution_type,
            )

        return HyperPlane(new_grid, values)


def _grid_without_last_axis(grid: Grid) -> Grid:
    """Return a grid without its trailing dataset-index axis."""
    keys = grid.keys()[:-1]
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
    resulting histogram density informative. When the samples are too few or
    degenerate for Silverman binning (for example a single row or a constant
    dimension), a single covering bin is used as a fallback. ``limits="last"``
    clamps out-of-range values so every stored sample maps to a bin.
    """
    try:
        return MarginalLocality.from_bin_limits(BinLimits.from_silverman(samples), limits="last")
    except ValueError:
        pass

    limits_per_dim: list[np.ndarray] = []
    for dim_index in range(samples.shape[1]):
        lower = float(np.min(samples[:, dim_index]))
        upper = float(np.max(samples[:, dim_index]))
        if lower == upper:
            limits_per_dim.append(np.array([lower - 0.5, upper + 0.5], dtype=float))
        else:
            limits_per_dim.append(np.array([lower, upper], dtype=float))
    return MarginalLocality(bin_limits=limits_per_dim, limits="last")


def _kernel_for_samples(samples: np.ndarray) -> NormalizedGaussianKernel:
    """Return a normalized Gaussian kernel that can evaluate the provided samples.

    The kernel is normalized (integrates to 1) because it backs a
    :class:`KDEDistribution` density rather than a local-PDP weighting.
    """
    try:
        bandwidth = Bandwidth.from_silverman(samples)
    except ValueError:
        widths = np.ptp(samples, axis=0).reshape(-1)
        widths[widths <= 0.0] = 1.0
        bandwidth = Bandwidth.from_diagonal(widths**2)
    return NormalizedGaussianKernel(bandwidth)
