"""Locality context for named locality registration and grid weighting."""

from __future__ import annotations

import numpy as np
from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring import ConfigurationContext
from fgx.mathing.dataholding import HyperPlane
from fgx.mathing.localiting import Locality, UniformLocality
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.utilizing.structuring import GenericRegistry


class LocalityContext:
    """Store named locality implementations and derive grid-aligned weights.

    Built-in entries are registered on construction:

    - ``"marginal"``: :class:`MarginalLocality` using Silverman-derived bins.
    - ``"kernel"``: :class:`GaussianKernel` using
      :meth:`Bandwidth.from_silverman`.
    - ``"uniform"``: :class:`UniformLocality` with constant value ``1.0``.
    """

    def __init__(self, configuration_context: ConfigurationContext) -> None:
        """Initialize the locality context.

        Args:
            configuration_context: Configuration context whose virtual dataset
                will be weighted by registered locality functions.
        """
        self.configuration_context = configuration_context
        self.registry = GenericRegistry(Locality)  # type: ignore[type-abstract]
        self._weights_cache: dict[tuple[str, tuple[object, ...]], HyperPlane] = {}
        self._register_builtins()

    def register(self, name: str, locality: Locality) -> None:
        """Register a locality implementation under a name."""
        self.registry.register(name, locality)

    def weights(self, name: str, point: ndarray) -> HyperPlane:
        """Return locality weights for ``point`` over the virtual grid."""
        point_array = np.asarray(point).reshape(-1)
        cache_key = (name, tuple(point_array.tolist()))
        if cache_key in self._weights_cache:
            return self._weights_cache[cache_key]

        locality = self.registry.get(name)
        grid = self.configuration_context.get_grid()
        virtual_dataframe = self.configuration_context.virtual_dataframe()
        values = np.asarray(
            [
                locality.locality(point_array, np.asarray(row).reshape(-1))
                for row in virtual_dataframe.to_numpy()
            ],
            dtype=float,
        ).reshape(grid.shape())
        weights = HyperPlane(grid, values)
        self._weights_cache[cache_key] = weights
        return weights

    def _register_builtins(self) -> None:
        """Register the default built-in locality implementations."""
        dataset = self.configuration_context.base_configuration.dataset
        numeric_dataset = _dataset_to_numeric_array(dataset)

        self.registry.register(
            "marginal",
            _default_marginal_locality(numeric_dataset),
        )
        self.registry.register(
            "kernel",
            _default_kernel_locality(numeric_dataset),
        )
        self.registry.register("uniform", UniformLocality())


def _dataset_to_numeric_array(dataset: DataFrame | ndarray) -> np.ndarray:
    """Return the base dataset as a numeric NumPy array."""
    if isinstance(dataset, DataFrame):
        return np.asarray(dataset.to_numpy(dtype=float), dtype=float)
    array = np.asarray(dataset, dtype=float)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def _default_marginal_locality(dataset: np.ndarray) -> MarginalLocality:
    """Return the default marginal locality for the dataset."""
    try:
        bin_limits = BinLimits.from_silverman(dataset)
    except (ValueError, ZeroDivisionError, OverflowError):
        bin_limits = BinLimits(_fallback_limits(dataset))
    return MarginalLocality.from_bin_limits(bin_limits)


def _default_kernel_locality(dataset: np.ndarray) -> GaussianKernel:
    """Return the default kernel locality for the dataset."""
    try:
        bandwidth = Bandwidth.from_silverman(dataset)
    except ValueError:
        bandwidth = Bandwidth.from_diagonal(_fallback_widths(dataset))
    return GaussianKernel(bandwidth)


def _fallback_widths(dataset: np.ndarray) -> np.ndarray:
    """Return positive fallback bandwidth widths for each dataset dimension."""
    widths = np.ptp(dataset, axis=0)
    widths = np.asarray(widths, dtype=float).reshape(-1)
    widths[widths <= 0.0] = 1.0
    return widths


def _fallback_limits(dataset: np.ndarray) -> list[np.ndarray]:
    """Return positive-width fallback histogram limits for each dimension."""
    limits_per_dim: list[np.ndarray] = []
    for dim_index in range(dataset.shape[1]):
        lower = float(np.min(dataset[:, dim_index]))
        upper = float(np.max(dataset[:, dim_index]))
        if lower == upper:
            limits_per_dim.append(np.array([lower - 0.5, upper + 0.5], dtype=float))
        else:
            limits_per_dim.append(np.array([lower, upper], dtype=float))
    return limits_per_dim
