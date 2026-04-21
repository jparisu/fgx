from __future__ import annotations

import pytest
import numpy as np

from fgx.mathing.dataholding import Grid


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_list_axes_assigns_integer_keys() -> None:
    g = Grid([np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])])
    assert g.keys() == (0, 1)


def test_dict_axes_preserves_named_keys() -> None:
    g = Grid({"x": np.array([0.0, 1.0]), "y": np.array([0.0, 0.5, 1.0])})
    assert g.keys() == ("x", "y")


def test_non_1d_axis_raises() -> None:
    with pytest.raises(ValueError):
        Grid([np.array([[1.0, 2.0], [3.0, 4.0]])])


def test_empty_axes_raises() -> None:
    with pytest.raises(ValueError):
        Grid([])


# ---------------------------------------------------------------------------
# dim
# ---------------------------------------------------------------------------


def test_dim_returns_number_of_axes_list() -> None:
    g = Grid([np.arange(3), np.arange(5), np.arange(2)])
    assert g.dim() == 3


def test_dim_returns_number_of_axes_dict() -> None:
    g = Grid({"a": np.arange(4), "b": np.arange(6)})
    assert g.dim() == 2


def test_dim_single_axis() -> None:
    g = Grid([np.arange(10)])
    assert g.dim() == 1


def test_dim_many_axes() -> None:
    g = Grid([np.arange(2)] * 5)
    assert g.dim() == 5


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------


def test_shape_matches_axis_lengths_list() -> None:
    g = Grid([np.arange(3), np.arange(5)])
    assert g.shape() == (3, 5)


def test_shape_matches_axis_lengths_dict() -> None:
    g = Grid({"x": np.arange(4), "y": np.arange(2), "z": np.arange(7)})
    assert g.shape() == (4, 2, 7)


def test_shape_single_dimension() -> None:
    g = Grid([np.arange(8)])
    assert g.shape() == (8,)


def test_shape_length_one_axes() -> None:
    g = Grid([np.array([42.0]), np.array([0.0])])
    assert g.shape() == (1, 1)


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------


def test_keys_integer_defaults_are_in_order() -> None:
    g = Grid([np.arange(2), np.arange(3), np.arange(4)])
    assert g.keys() == (0, 1, 2)


def test_keys_named_preserved_in_insertion_order() -> None:
    g = Grid({"z": np.arange(2), "a": np.arange(3)})
    assert g.keys() == ("z", "a")


def test_keys_single_axis() -> None:
    g = Grid([np.arange(5)])
    assert g.keys() == (0,)


# ---------------------------------------------------------------------------
# get
# ---------------------------------------------------------------------------


def test_get_single_integer_key_returns_array() -> None:
    axis = np.array([1.0, 2.0, 3.0])
    g = Grid([axis])
    result = g.get(0)
    np.testing.assert_array_equal(result, axis)


def test_get_single_named_key_returns_array() -> None:
    axis = np.array([10.0, 20.0])
    g = Grid({"x": axis})
    result = g.get("x")
    np.testing.assert_array_equal(result, axis)


def test_get_multiple_keys_returns_tuple_of_arrays() -> None:
    ax0 = np.arange(3.0)
    ax1 = np.arange(5.0)
    g = Grid([ax0, ax1])
    result = g.get(0, 1)
    assert isinstance(result, tuple)
    np.testing.assert_array_equal(result[0], ax0)
    np.testing.assert_array_equal(result[1], ax1)


def test_get_unknown_key_raises() -> None:
    g = Grid([np.arange(3)])
    with pytest.raises(KeyError):
        g.get("missing")


# ---------------------------------------------------------------------------
# __getitem__
# ---------------------------------------------------------------------------


def test_getitem_integer_key_returns_array() -> None:
    axis = np.array([7.0, 8.0])
    g = Grid([axis, np.arange(2.0)])
    np.testing.assert_array_equal(g[0], axis)


def test_getitem_named_key_returns_array() -> None:
    axis = np.array([0.0, 0.5, 1.0])
    g = Grid({"t": axis})
    np.testing.assert_array_equal(g["t"], axis)


def test_getitem_missing_key_raises() -> None:
    g = Grid([np.arange(3)])
    with pytest.raises(KeyError):
        _ = g[99]


# ---------------------------------------------------------------------------
# point
# ---------------------------------------------------------------------------


def test_point_returns_coordinate_values() -> None:
    g = Grid([np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0])])
    p = g.point(1, 0)
    assert p == (20.0, 1.0)


def test_point_first_and_last_corners() -> None:
    g = Grid([np.array([0.0, 1.0]), np.array([5.0, 6.0, 7.0])])
    assert g.point(0, 0) == (0.0, 5.0)
    assert g.point(1, 2) == (1.0, 7.0)


def test_point_wrong_number_of_indices_raises() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    with pytest.raises(ValueError):
        g.point(0)


def test_point_out_of_bounds_index_raises() -> None:
    g = Grid([np.array([1.0, 2.0])])
    with pytest.raises(IndexError):
        g.point(5)
