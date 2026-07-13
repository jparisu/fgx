"""Unit tests for the grid dimension binding."""

from __future__ import annotations

import pytest

from fgx.explaining.binding import (
    DatasetDimension,
    FeatureDimension,
    GridBinding,
    TechniqueDimension,
)


def test_dimension_entries_and_size() -> None:
    dimension = TechniqueDimension(["PDP", "l-PDP"])
    assert dimension.kind() == "technique"
    assert dimension.entries() == ["PDP", "l-PDP"]
    assert dimension.size() == 2


def test_dimension_labels() -> None:
    assert FeatureDimension(["x1", "x2"]).label(1) == "x2"


def test_empty_dimension_raises() -> None:
    with pytest.raises(ValueError):
        FeatureDimension([])


def test_grid_binding_coordinate_resolution() -> None:
    binding = GridBinding(
        TechniqueDimension(["PDP", "l-PDP"]),
        FeatureDimension(["x1", "x2"]),
        fixed={"dataset": "d0"},
    )
    assert binding.rows() == 2
    assert binding.cols() == 2
    coord = binding.coordinate(1, 0)
    assert coord.technique == "l-PDP"
    assert coord.feature == "x1"
    assert coord.dataset == "d0"


def test_grid_binding_labels() -> None:
    binding = GridBinding(
        TechniqueDimension(["PDP"]),
        FeatureDimension(["x1", "x2"]),
        fixed={"dataset": "d0"},
    )
    assert binding.row_labels() == ["PDP"]
    assert binding.col_labels() == ["x1", "x2"]


def test_grid_binding_same_kind_raises() -> None:
    with pytest.raises(ValueError):
        GridBinding(
            FeatureDimension(["x1"]),
            FeatureDimension(["x2"]),
            fixed={"technique": "PDP", "dataset": "d0"},
        )


def test_grid_binding_missing_fixed_raises() -> None:
    with pytest.raises(ValueError):
        GridBinding(
            TechniqueDimension(["PDP"]),
            FeatureDimension(["x1"]),
            fixed={},  # dataset missing
        )


def test_grid_binding_dataset_dimension() -> None:
    binding = GridBinding(
        DatasetDimension(["a", "b"]),
        TechniqueDimension(["PDP"]),
        fixed={"feature": "x1"},
    )
    coord = binding.coordinate(1, 0)
    assert coord.dataset == "b"
    assert coord.feature == "x1"
