from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.dataholding import Grid, HyperPlane

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_construction_with_matching_shape_succeeds() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    values = np.zeros((3, 4))
    hs = HyperPlane(g, values)
    assert hs.shape() == (3, 4)


def test_construction_with_mismatched_shape_raises() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    bad_values = np.zeros((2, 4))
    with pytest.raises(ValueError):
        HyperPlane(g, bad_values)


def test_construction_with_wrong_ndim_raises() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    bad_values = np.zeros((3,))
    with pytest.raises(ValueError):
        HyperPlane(g, bad_values)


# ---------------------------------------------------------------------------
# dim
# ---------------------------------------------------------------------------


def test_dim_delegates_to_grid() -> None:
    g = Grid([np.arange(2.0), np.arange(3.0), np.arange(4.0)])
    values = np.zeros((2, 3, 4))
    hs = HyperPlane(g, values)
    assert hs.dim() == 3


def test_dim_single_dimension() -> None:
    g = Grid([np.arange(5.0)])
    hs = HyperPlane(g, np.zeros(5))
    assert hs.dim() == 1


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------


def test_shape_matches_grid_shape() -> None:
    g = Grid([np.arange(3.0), np.arange(5.0)])
    hs = HyperPlane(g, np.ones((3, 5)))
    assert hs.shape() == (3, 5)


def test_shape_matches_values_shape() -> None:
    g = Grid([np.arange(2.0), np.arange(4.0)])
    values = np.arange(8.0).reshape(2, 4)
    hs = HyperPlane(g, values)
    assert hs.shape() == values.shape


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def test_grid_returns_backing_grid() -> None:
    g = Grid([np.arange(3.0)])
    hs = HyperPlane(g, np.zeros(3))
    assert hs.grid() is g


# ---------------------------------------------------------------------------
# get
# ---------------------------------------------------------------------------


def test_get_returns_correct_value_at_index() -> None:
    g = Grid([np.array([0.0, 1.0, 2.0]), np.array([0.0, 10.0])])
    values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    hs = HyperPlane(g, values)
    assert hs.get(0, 0) == pytest.approx(1.0)
    assert hs.get(2, 1) == pytest.approx(6.0)


def test_get_first_element() -> None:
    g = Grid([np.arange(4.0)])
    hs = HyperPlane(g, np.array([10.0, 20.0, 30.0, 40.0]))
    assert hs.get(0) == pytest.approx(10.0)


def test_get_out_of_bounds_raises() -> None:
    g = Grid([np.arange(2.0)])
    hs = HyperPlane(g, np.array([1.0, 2.0]))
    with pytest.raises(IndexError):
        hs.get(5)


# ---------------------------------------------------------------------------
# __getitem__
# ---------------------------------------------------------------------------


def test_getitem_single_index() -> None:
    g = Grid([np.arange(3.0)])
    hs = HyperPlane(g, np.array([7.0, 8.0, 9.0]))
    assert hs[0] == pytest.approx(7.0)
    assert hs[2] == pytest.approx(9.0)


def test_getitem_tuple_index() -> None:
    g = Grid([np.arange(2.0), np.arange(3.0)])
    values = np.arange(6.0).reshape(2, 3)
    hs = HyperPlane(g, values)
    assert hs[1, 2] == pytest.approx(values[1, 2])


def test_getitem_matches_get() -> None:
    g = Grid([np.arange(3.0), np.arange(4.0)])
    values = np.random.default_rng(0).random((3, 4))
    hs = HyperPlane(g, values)
    assert hs[2, 1] == pytest.approx(hs.get(2, 1))


# ---------------------------------------------------------------------------
# from_function
# ---------------------------------------------------------------------------


def test_from_function_populates_values_correctly() -> None:
    g = Grid([np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])])
    hs = HyperPlane.from_function(g, lambda x, y: x + y)
    assert hs.get(0, 0) == pytest.approx(0.0)
    assert hs.get(1, 2) == pytest.approx(3.0)


def test_from_function_shape_matches_grid() -> None:
    g = Grid([np.arange(4.0), np.arange(5.0)])
    hs = HyperPlane.from_function(g, lambda x, y: x * y)
    assert hs.shape() == (4, 5)


def test_from_function_constant_function() -> None:
    g = Grid([np.arange(3.0), np.arange(3.0)])
    hs = HyperPlane.from_function(g, lambda x, y: 42.0)
    for i in range(3):
        for j in range(3):
            assert hs.get(i, j) == pytest.approx(42.0)


def test_from_function_single_dimension() -> None:
    g = Grid([np.array([1.0, 2.0, 3.0])])
    hs = HyperPlane.from_function(g, lambda x: x**2)
    assert hs.get(0) == pytest.approx(1.0)
    assert hs.get(2) == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_single_dimension_grid_full_workflow() -> None:
    g = Grid([np.linspace(0.0, 1.0, 5)])
    hs = HyperPlane(g, np.linspace(0.0, 1.0, 5))
    assert hs.dim() == 1
    assert hs.shape() == (5,)
    assert hs.get(4) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# reduce — shape
# ---------------------------------------------------------------------------


def test_reduce_drops_the_reduced_axis_from_shape() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(4.0)})
    hs = HyperPlane(g, np.ones((3, 4)))
    result = hs.reduce("y", "sum")
    assert result.shape() == (3,)


def test_reduce_drops_first_axis_from_shape() -> None:
    g = Grid({"a": np.arange(2.0), "b": np.arange(5.0), "c": np.arange(3.0)})
    hs = HyperPlane(g, np.ones((2, 5, 3)))
    result = hs.reduce("a", "mean")
    assert result.shape() == (5, 3)


def test_reduce_result_grid_excludes_reduced_key() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(4.0)})
    hs = HyperPlane(g, np.ones((3, 4)))
    result = hs.reduce("x", "sum")
    assert "x" not in result.grid().keys()
    assert "y" in result.grid().keys()


# ---------------------------------------------------------------------------
# reduce — correct values for each statistic
# ---------------------------------------------------------------------------


def test_reduce_sum_is_correct() -> None:
    g = Grid({"row": np.arange(2.0), "col": np.arange(3.0)})
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    hs = HyperPlane(g, values)
    result = hs.reduce("row", "sum")
    expected = np.array([5.0, 7.0, 9.0])
    np.testing.assert_allclose(result._values, expected)


def test_reduce_mean_is_correct() -> None:
    g = Grid({"row": np.arange(2.0), "col": np.arange(3.0)})
    values = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    hs = HyperPlane(g, values)
    result = hs.reduce("row", "mean")
    expected = np.array([2.0, 3.0, 4.0])
    np.testing.assert_allclose(result._values, expected)


def test_reduce_median_is_correct() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(2.0)})
    values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    hs = HyperPlane(g, values)
    result = hs.reduce("x", "median")
    expected = np.array([3.0, 4.0])
    np.testing.assert_allclose(result._values, expected)


def test_reduce_max_is_correct() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(2.0)})
    values = np.array([[1.0, 6.0], [3.0, 2.0], [5.0, 4.0]])
    hs = HyperPlane(g, values)
    result = hs.reduce("x", "max")
    expected = np.array([5.0, 6.0])
    np.testing.assert_allclose(result._values, expected)


def test_reduce_min_is_correct() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(2.0)})
    values = np.array([[1.0, 6.0], [3.0, 2.0], [5.0, 4.0]])
    hs = HyperPlane(g, values)
    result = hs.reduce("x", "min")
    expected = np.array([1.0, 2.0])
    np.testing.assert_allclose(result._values, expected)


def test_reduce_along_last_axis() -> None:
    g = Grid({"f1": np.arange(3.0), "n": np.arange(4.0)})
    values = np.ones((3, 4)) * 2.0
    hs = HyperPlane(g, values)
    result = hs.reduce("n", "sum")
    expected = np.full((3,), 8.0)
    np.testing.assert_allclose(result._values, expected)


# ---------------------------------------------------------------------------
# reduce — error cases
# ---------------------------------------------------------------------------


def test_reduce_raises_on_unknown_key() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(4.0)})
    hs = HyperPlane(g, np.ones((3, 4)))
    with pytest.raises(KeyError):
        hs.reduce("z", "sum")


def test_reduce_raises_on_unsupported_statistic() -> None:
    g = Grid({"x": np.arange(3.0), "y": np.arange(4.0)})
    hs = HyperPlane(g, np.ones((3, 4)))
    with pytest.raises(ValueError):
        hs.reduce("x", "variance")


# ---------------------------------------------------------------------------
# values and NumPy conversion
# ---------------------------------------------------------------------------


def _plane(values: np.ndarray) -> HyperPlane:
    return HyperPlane(Grid({"a": np.arange(2.0), "b": np.arange(3.0)}), values)


def test_values_returns_the_array_in_grid_order() -> None:
    values = np.arange(6.0).reshape(2, 3)

    np.testing.assert_array_equal(_plane(values).values(), values)


def test_values_keeps_object_cells() -> None:
    cells = np.empty((2, 3), dtype=object)
    cells[...] = None
    cells[1, 2] = {"yes": 0.4}

    assert _plane(cells).values()[1, 2] == {"yes": 0.4}


def test_values_is_a_read_only_view_edge_case() -> None:
    plane = _plane(np.zeros((2, 3)))

    with pytest.raises(ValueError, match="read-only"):
        plane.values()[0, 0] = 1.0
    copy = plane.values().copy()
    copy[0, 0] = 1.0
    assert plane.get(0, 0) == 0.0


def test_asarray_gives_the_values_with_a_dtype() -> None:
    plane = _plane(np.arange(6.0).reshape(2, 3))

    np.testing.assert_array_equal(np.asarray(plane), plane.values())
    assert np.asarray(plane, dtype=int).dtype == np.int_


def test_array_copy_is_independent() -> None:
    plane = _plane(np.zeros((2, 3)))

    copy = np.array(plane, copy=True)
    copy[0, 0] = 5.0

    assert plane.get(0, 0) == 0.0
