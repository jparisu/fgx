import numpy as np

from fgx.mathing.limits import ABS_TOL, REL_TOL, close_enough


def test_close_enough_scalar_and_array() -> None:
    assert bool(close_enough(1.0, 1.0 + ABS_TOL))
    assert not bool(close_enough(1.0, 1.1, rel_tol=REL_TOL, abs_tol=ABS_TOL))

    result = close_enough(np.array([1.0, 2.0]), np.array([1.0 + ABS_TOL, 2.1]))
    assert result.shape == (2,)
    assert result.dtype == np.bool_
    assert bool(result[0])
    assert not bool(result[1])
