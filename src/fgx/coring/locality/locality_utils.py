"""Locality helpers for coring contexts."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes
from fgx.mathing.kerneling.kerneling import create_default_kernel
from fgx.mathing.localiting.locality import (
    CategoricalLocality,
    KernelLocality,
    Locality,
    MarginalLocality,
    MultidimensionalLocality,
    UniformLocality,
)
from fgx.mathing.localiting.MarginalDivision import MarginalDivision


def generate_uniform_locality(configuration: CoreConfiguration) -> UniformLocality:
    """Generate a uniform locality metric.

    Args:
        configuration: Core configuration (unused, kept for API consistency).

    Returns:
        UniformLocality: Locality that assigns weight ``1.0`` everywhere.
    """
    _ = configuration
    return UniformLocality()


def generate_marginal_locality(configuration: CoreConfiguration) -> MultidimensionalLocality:
    """Generate default marginal locality over configured study features.

    Args:
        configuration: Core configuration with study features and source data.

    Returns:
        MultidimensionalLocality: Product of per-feature marginal/categorical localities.
    """
    localities: list[Locality] = []
    for feature in configuration.study_features:
        if feature.is_numeric():
            values = np.asarray(feature.feature_values, dtype=float)
            localities.append(
                MarginalLocality(
                    marginal_division=MarginalDivision.by_proportion(
                        data=configuration.base.df_X[feature.study_feature].to_numpy(),
                        use_silverman=True,
                        min_limit=float(values[0]),
                        max_limit=float(values[-1]),
                    )
                )
            )
        else:
            localities.append(CategoricalLocality(w=0.0))

    return MultidimensionalLocality(localities)


def generate_kernel_locality(configuration: CoreConfiguration) -> MultidimensionalLocality:
    """Generate default kernel locality over configured study features.

    Args:
        configuration: Core configuration with study features and source data.

    Returns:
        MultidimensionalLocality: Product of per-feature kernel/categorical localities.
    """
    localities: list[Locality] = []
    for feature in configuration.study_features:
        if feature.is_numeric():
            localities.append(
                KernelLocality(
                    kernel=create_default_kernel(configuration.base.df_X[[feature.study_feature]]),
                )
            )
        else:
            localities.append(CategoricalLocality(w=0.1))

    return MultidimensionalLocality(localities)


def default_localities(configuration: CoreConfiguration) -> dict[str, Locality]:
    """Return built-in localities with reserved names.

    Args:
        configuration: Core configuration with study features and source data.

    Returns:
        dict[str, Locality]: Built-in locality mapping with reserved keys.
    """
    return {
        "__uniform__": generate_uniform_locality(configuration),
        "__marginal__": generate_marginal_locality(configuration),
        "__kernel__": generate_kernel_locality(configuration),
    }


def reckon_locality_weights(configuration: CoreConfiguration, locality: Locality) -> StackedHyperPlanes:
    """Compute locality weights for each sample at each grid point.

    Args:
        configuration: Core configuration with study grid and data.
        locality: Locality metric used to compare sample and grid points.

    Returns:
        StackedHyperPlanes: One weight plane per sample over the study grid.
    """
    grid = configuration.get_grid()
    study_features = configuration.features_to_study()

    sample_values = configuration.base.df_X[study_features].to_numpy()

    mesh = np.meshgrid(*grid.grid, indexing="ij")
    flattened_grid_points = np.stack([axis.reshape(-1) for axis in mesh], axis=1)

    n_samples = sample_values.shape[0]
    n_grid_points = flattened_grid_points.shape[0]

    weights = np.empty((n_samples, n_grid_points), dtype=float)
    for sample_idx in range(n_samples):
        sample = sample_values[sample_idx]
        for grid_idx in range(n_grid_points):
            weights[sample_idx, grid_idx] = locality(sample, flattened_grid_points[grid_idx])

    grid_shape = grid.shape()
    targets = [weights[sample_idx].reshape(grid_shape) for sample_idx in range(n_samples)]

    return StackedHyperPlanes(
        base=grid,
        targets=targets,
        plane_names=[f"sample_{idx}" for idx in range(n_samples)],
    )


def is_default_locality_name(name: str) -> bool:
    """Return whether ``name`` is one of the reserved default locality names.

    Args:
        name: Candidate locality name.

    Returns:
        bool: ``True`` when ``name`` is reserved.
    """
    return name in {"__uniform__", "__marginal__", "__kernel__"}


def default_locality_aliases() -> Mapping[str, str]:
    """Return plain-name aliases for reserved default localities.

    Returns:
        Mapping[str, str]: Plain alias to reserved-name mapping.
    """
    return {
        "uniform": "__uniform__",
        "marginal": "__marginal__",
        "kernel": "__kernel__",
    }
