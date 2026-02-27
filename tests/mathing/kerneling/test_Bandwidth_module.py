import numpy as np
import pandas as pd
import pytest

from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.limits import EXTREME_BANDWIDTH_VALUE


def test_bandwidth_core_methods() -> None:
    matrix = np.array([[2.0, 0.0], [0.0, 3.0]])
    bw = Bandwidth(matrix)

    assert bw.check()
    np.testing.assert_array_equal(bw.matrix(), matrix)
    np.testing.assert_allclose(bw.inverse(), np.linalg.inv(matrix))
    assert bw.determinant() == pytest.approx(6.0)
    assert bw.dimension() == 2
    assert len(bw) == 2
    assert bw[0, 0] == 2.0
    assert str(bw) == str(matrix)

    bw2 = Bandwidth(matrix.copy())
    assert bw == bw2
    assert not (bw == object())


def test_bandwidth_check_error_paths() -> None:
    assert not Bandwidth(np.array([1.0, 2.0])).check(throw=False)
    assert not Bandwidth(np.array([[1.0, 2.0, 3.0]])).check(throw=False)
    assert not Bandwidth(np.array([[1.0, -1.0], [0.0, 1.0]])).check(throw=False)
    assert not Bandwidth(np.array([[1.0, 0.0], [1.0, 1.0]])).check(throw=False)
    assert not Bandwidth(np.array([[1.0, 0.0], [0.0, 0.0]])).check(throw=False)


def test_bandwidth_static_builders_and_scaling() -> None:
    sigma = np.array([[4.0, 0.0], [0.0, 9.0]])
    bw_var = Bandwidth.reckon_variance_bandwidth(sigma, proportion=0.5)
    np.testing.assert_allclose(bw_var.matrix(), 0.5 * sigma)

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 3.0, 4.0]})
    bw_var_df = Bandwidth.reckon_variance_bandwidth_from_data(df)
    assert bw_var_df.dimension() == 2

    bw_silver = Bandwidth.reckon_silverman_bandwidth(samples=10, sigma=np.array([1.0, 2.0]), factor=2.0)
    assert bw_silver.dimension() == 2

    bw_silver_df = Bandwidth.reckon_silverman_bandwidth_from_data(df, factor=1.5)
    assert bw_silver_df.dimension() == 2

    series_bw = Bandwidth.reckon_silverman_bandwidth_from_data(df["a"], factor=1.0)
    assert series_bw.dimension() == 1

    assert bw_var.scale(1.0) is bw_var
    with pytest.raises(ValueError, match="positive"):
        bw_var.scale(0.0)
    bw_scaled = bw_var.scale(2.0)
    np.testing.assert_allclose(bw_scaled.matrix(), bw_var.matrix() * 2.0)

    id_bw = Bandwidth.build_identity(3)
    uni_bw = Bandwidth.build_univariate(2.5)
    diag_bw = Bandwidth.build_diagonal(np.array([1.0, 2.0]))
    delta_bw = Bandwidth.build_delta(2)
    inf_bw = Bandwidth.build_infinite(2)

    assert id_bw.dimension() == 3
    assert uni_bw.matrix().shape == (1, 1)
    np.testing.assert_array_equal(np.diag(diag_bw.matrix()), np.array([1.0, 2.0]))
    assert np.allclose(np.diag(delta_bw.matrix()), np.ones(2) / EXTREME_BANDWIDTH_VALUE)
    assert np.allclose(np.diag(inf_bw.matrix()), np.ones(2) * EXTREME_BANDWIDTH_VALUE)
