from __future__ import annotations

import pytest
import numpy as np

from fgx.mathing.gridding import Grid, HyperSpace


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_construction_with_matching_shape_succeeds() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    values = np.zeros((3, 4))
    hs = HyperSpace(g, values)
    assert hs.shape() == (3, 4)


def test_construction_with_mismatched_shape_raises() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    bad_values = np.zeros((2, 4))
    with pytest.raises(ValueError):
        HyperSpace(g, bad_values)


def test_construction_with_wrong_ndim_raises() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    bad_values = np.zeros((3,))
    with pytest.raises(ValueError):
        HyperSpace(g, bad_values)


# ---------------------------------------------------------------------------
# dim
# ---------------------------------------------------------------------------


def test_dim_delegates_to_grid() -> None:
    g = Grid([np.arange(2.0), np.arange(3.0), np.arange(4.0)])
    values = np.zeros((2, 3, 4))
    hs = HyperSpace(g, values)
    assert hs.dim() == 3


def test_dim_single_dimension() -> None:
    g = Grid([np.arange(5.0)])
    hs = HyperSpace(g, np.zeros(5))
    assert hs.dim() == 1


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------


def test_shape_matches_grid_shape() -> None:
    g = Grid([np.arange(3.0), np.arange(5.0)])
    hs = HyperSpace(g, np.ones((3, 5)))
    assert hs.shape() == (3, 5)


def test_shape_matches_values_shape() -> None:
    g = Grid([np.arange(2.0), np.arange(4.0)])
    values = np.arange(8.0).reshape(2, 4)
    hs = HyperSpace(g, values)
    assert hs.shape() == values.shape


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def test_grid_returns_backing_grid() -> None:
    g = Grid([np.arange(3.0)])
    hs = HyperSpace(g, np.zeros(3))
    assert hs.grid() is g


# ---------------------------------------------------------------------------
# get
# ---------------------------------------------------------------------------


def test_get_returns_correct_value_at_index() -> None:
    g = Grid([np.array([0.0, 1.0, 2.0]), np.array([0.0, 10.0])])
    values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    hs = HyperSpace(g, values)
    assert hs.get(0, 0) == pytest.approx(1.0)
    assert hs.get(2, 1) == pytest.approx(6.0)


def test_get_first_element() -> None:
    g = Grid([np.arange(4.0)])
    hs = HyperSpace(g, np.array([10.0, 20.0, 30.0, 40.0]))
    assert hs.get(0) == pytest.approx(10.0)


def test_get_out_of_bounds_raises() -> None:
    g = Grid([np.arange(2.0)])
    hs = HyperSpace(g, np.array([1.0, 2.0]))
    with pytest.raises(IndexError):
        hs.get(5)


# ---------------------------------------------------------------------------
# __getitem__
# ---------------------------------------------------------------------------


def test_getitem_single_index() -> None:
    g = Grid([np.arange(3.0)])
    hs = HyperSpace(g, np.array([7.0, 8.0, 9.0]))
    assert hs[0] == pytest.approx(7.0)
    assert hs[2] == pytest.approx(9.0)


def test_getitem_tuple_index() -> None:
    g = Grid([np.arange(2.0), np.arange(3.0)])
    values = np.arange(6.0).reshape(2, 3)
    hs = HyperSpace(g, values)
    assert hs[1, 2] == pytest.approx(values[1, 2])


def test_getitem_matches_get() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    values = np.random.default_rng(0).random((3, 4))
    hs = HyperSpace(g, values)
    assert hs[2, 1] == pytest.approx(hs.get(2, 1))


# ---------------------------------------------------------------------------
# from_function
# ---------------------------------------------------------------------------


def test_from_function_populates_values_correctly() -> None:
    g = Grid([np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])])
    hs = HyperSpace.from_function(g, lambda x, y: x + y)
    assert hs.get(0, 0) == pytest.approx(0.0)
    assert hs.get(1, 2) == pytest.approx(3.0)


def test_from_function_shape_matches_grid() -> None:
    g = Grid([np.arange(4.0), np.arange(5.0)])
    hs = HyperSpace.from_function(g, lambda x, y: x * y)
    assert hs.shape() == (4, 5)


def test_from_function_constant_function() -> None:
    g = Grid([np.arange(3.0), np.arange(3.0)])
    hs = HyperSpace.from_function(g, lambda x, y: 42.0)
    for i in range(3):
        for j in range(3):
            assert hs.get(i, j) == pytest.approx(42.0)


def test_from_function_single_dimension() -> None:
    g = Grid([np.array([1.0, 2.0, 3.0])])
    hs = HyperSpace.from_function(g, lambda x: x ** 2)
    assert hs.get(0) == pytest.approx(1.0)
    assert hs.get(2) == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_single_dimension_grid_full_workflow() -> None:
    g = Grid([np.linspace(0.0, 1.0, 5)])
    hs = HyperSpace(g, np.linspace(0.0, 1.0, 5))
    assert hs.dim() == 1
    assert hs.shape() == (5,)
    assert hs.get(4) == pytest.approx(1.0)
