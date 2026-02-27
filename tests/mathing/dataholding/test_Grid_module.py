import numpy as np
import pytest

from fgx.mathing.dataholding.Grid import Grid


def test_grid_check_shape_and_getitem() -> None:
    grid = Grid(grid=[np.array([0.0, 1.0]), np.array([10.0, 20.0, 30.0])])

    assert grid.check()
    assert grid.shape() == (2, 3)
    np.testing.assert_array_equal(grid[1], np.array([10.0, 20.0, 30.0]))


def test_grid_check_fails_on_invalid_dimensions() -> None:
    bad_empty = Grid(grid=[])
    assert not bad_empty.check(throw=False)
    with pytest.raises(ValueError, match="at least 1"):
        bad_empty.check()

    bad_ndim = Grid(grid=[np.array([[1.0, 2.0]])])
    assert not bad_ndim.check(throw=False)
    with pytest.raises(ValueError, match="1D"):
        bad_ndim.check()


def test_grid_dimension_name_methods_and_private_lookup() -> None:
    grid = Grid(grid=[np.array([0.0]), np.array([1.0])])

    assert not grid.has_dimension_names()
    with pytest.raises(ValueError, match="not set"):
        grid.get_dimension_names()
    with pytest.raises(ValueError, match="not set"):
        grid.get_dimension_name(0)
    with pytest.raises(ValueError, match="not set"):
        grid._dimension_index_from_name("x")

    with pytest.raises(ValueError, match="length"):
        grid.set_dimension_names(["only"])
    with pytest.raises(ValueError, match="unique"):
        grid.set_dimension_names(["x", "x"])

    grid.set_dimension_names(["x", "y"])
    assert grid.has_dimension_names()
    assert grid.get_dimension_names() == ["x", "y"]
    assert grid.get_dimension_name(1) == "y"
    assert grid._dimension_index_from_name("x") == 0
    np.testing.assert_array_equal(grid["x"], np.array([0.0]))

    with pytest.raises(KeyError, match="not found"):
        grid._dimension_index_from_name("z")


def test_grid_name_validation_inside_check() -> None:
    grid = Grid(grid=[np.array([0.0]), np.array([1.0])], dimension_names=["x"])
    assert not grid.check(throw=False)

    grid.dimension_names = ["x", "x"]
    assert not grid.check(throw=False)
