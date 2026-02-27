import numpy as np
import pytest

from fgx.mathing.vectors import as_1d, check_1d_xy


def test_as_1d_handles_scalar_vector_matrix() -> None:
    scalar = as_1d(np.array(4.0))
    vector = as_1d([1.0, 2.0])
    matrix = as_1d(np.array([[1.0, 2.0], [3.0, 4.0]]))

    assert scalar.shape == (1,)
    assert vector.shape == (2,)
    assert matrix.shape == (4,)


def test_check_1d_xy_paths() -> None:
    x = np.array([1.0, 2.0])
    y = np.array([3.0, 4.0])
    assert check_1d_xy(x, y, cls="Vec")

    assert not check_1d_xy(np.array([1.0]), np.array([1.0, 2.0]), cls="Vec", throw=False)
    assert not check_1d_xy(np.array([[1.0]]), np.array([[1.0]]), cls="Vec", throw=False)

    with pytest.raises(ValueError, match="same shape"):
        check_1d_xy(np.array([1.0]), np.array([1.0, 2.0]), cls="Vec")

    with pytest.raises(ValueError, match="1-D"):
        check_1d_xy(np.array([[1.0]]), np.array([[1.0]]), cls="Vec")
