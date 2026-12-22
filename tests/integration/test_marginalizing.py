from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting.marginalizing import (
    BinLimits,
    DimensionIndependence,
    Limits,
    MarginalLocality,
)


def test_public_symbols_are_importable_from_marginalizing() -> None:
    assert BinLimits.__name__ == "BinLimits"
    assert MarginalLocality.__name__ == "MarginalLocality"
    assert DimensionIndependence.__name__ == "DimensionIndependence"
    assert Limits.__name__ == "Limits"


def test_marginalizing_end_to_end_workflow_without_internal_mocks() -> None:
    data = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ]
    )

    locality = MarginalLocality.from_distance(
        data=data,
        distance=np.array([1.0, 1.0]),
        smoothness=0.3,
        dimension_independence=DimensionIndependence.MULTIPLICATION,
        limits=Limits.LAST,
    )

    assert locality(np.array([0.2, 0.2]), np.array([0.8, 0.8])) == 1.0
    assert locality(np.array([0.2, 0.2]), np.array([1.8, 1.8])) == pytest.approx(0.09)


def test_marginalizing_modes_work_together_on_multidimensional_points() -> None:
    data = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 4.0, 6.0],
            [4.0, 8.0, 12.0],
        ]
    )

    locality = MarginalLocality.from_bins(
        data=data,
        n_bins=2,
        smoothness=0.5,
        dimension_independence=DimensionIndependence.ADDITION,
        limits=Limits.EXTENDED,
    )

    value = locality.locality(np.array([-1.0, 1.0, 1.0]), np.array([-0.3, 5.0, 1.0]))

    assert 0.0 <= value <= 1.0
    assert np.isfinite(value)


def test_bin_limits_and_marginal_locality_work_together_end_to_end() -> None:
    data = np.array(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
        ]
    )

    bin_limits = BinLimits.from_silverman(data)
    locality = MarginalLocality.from_bin_limits(
        bin_limits=bin_limits,
        smoothness=0.2,
        dimension_independence=DimensionIndependence.MULTIPLICATION,
        limits=Limits.LAST,
    )

    same_bin_value = locality(np.array([0.1, 0.1]), np.array([0.2, 0.3]))
    different_bin_value = locality(np.array([0.1, 0.1]), np.array([2.9, 5.9]))

    assert same_bin_value == pytest.approx(1.0)
    assert 0.0 <= different_bin_value <= 1.0


def test_constant_column_does_not_collapse_the_other_bins() -> None:
    """Regression: one constant column must not turn m-PDP into PDP."""
    rng = np.random.default_rng(0)
    data = np.column_stack([rng.normal(size=300), np.full(300, 1.0)])

    bin_limits = BinLimits.from_silverman_bins(data)
    locality = MarginalLocality.from_bin_limits(
        bin_limits, dimension_independence=DimensionIndependence.MULTIPLICATION
    )
    weights = locality.localities(np.array([0.0, 1.0]), data)

    assert bin_limits.limits[0].size > 3
    assert np.array_equal(bin_limits.limits[1], [0.5, 1.5])
    assert 0 < np.count_nonzero(weights) < data.shape[0]
