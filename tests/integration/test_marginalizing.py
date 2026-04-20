from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting.marginalizing import (
    DimensionIndependence,
    Limits,
    MarginalLocality,
)


def test_public_symbols_are_importable_from_marginalizing() -> None:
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
