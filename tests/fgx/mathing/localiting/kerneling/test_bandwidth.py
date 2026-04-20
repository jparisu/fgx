from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from fgx.mathing.localiting.kerneling import Bandwidth


def test_bandwidth_from_value_creates_one_dimensional_diagonal_matrix() -> None:
    bandwidth = Bandwidth.from_value(2.5)

    assert bandwidth.matrix.shape == (1, 1)
    assert np.array_equal(bandwidth.matrix, np.array([[2.5]]))


def test_bandwidth_from_diagonal_matches_input_values() -> None:
    values = np.array([1.0, 2.0, 3.0])

    bandwidth = Bandwidth.from_diagonal(values)

    assert np.array_equal(bandwidth.matrix, np.diag(values))


def test_bandwidth_from_diagonal_has_zero_off_diagonal_entries() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 2.0]))

    assert bandwidth.matrix[0, 1] == 0.0
    assert bandwidth.matrix[1, 0] == 0.0


def test_bandwidth_from_silverman_returns_positive_diagonal_entries() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 3.0],
            [2.0, 5.0],
            [3.0, 7.0],
        ]
    )

    bandwidth = Bandwidth.from_silverman(data)

    assert bandwidth.matrix.shape == (2, 2)
    assert np.allclose(bandwidth.matrix, np.diag(np.diag(bandwidth.matrix)))
    assert np.all(np.diag(bandwidth.matrix) > 0.0)


def test_bandwidth_from_silverman_matches_per_dimension_formula() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ]
    )

    bandwidth = Bandwidth.from_silverman(data)
    sample_count = data.shape[0]
    expected = 1.06 * np.std(data, axis=0, ddof=1) * sample_count ** (-1.0 / 5.0)

    assert np.allclose(np.diag(bandwidth.matrix), expected)


def test_bandwidth_from_silverman_rejects_single_sample_data() -> None:
    data = np.array([[1.0, 2.0]])

    with pytest.raises(ValueError):
        Bandwidth.from_silverman(data)


def test_bandwidth_from_std_scales_standard_deviations() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [2.0, 5.0],
            [4.0, 9.0],
        ]
    )

    bandwidth = Bandwidth.from_std(data, factor=2.0)
    expected = 2.0 * np.std(data, axis=0, ddof=1)

    assert np.allclose(np.diag(bandwidth.matrix), expected)


def test_bandwidth_from_std_rejects_non_positive_factor() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [2.0, 3.0],
        ]
    )

    with pytest.raises(ValueError):
        Bandwidth.from_std(data, factor=0.0)


def test_bandwidth_multiplication_scales_matrix_entries() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.5, 2.5]))

    scaled = bandwidth * 2.0

    assert np.array_equal(scaled.matrix, np.array([[3.0, 0.0], [0.0, 5.0]]))


def test_bandwidth_matrix_is_read_only() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 2.0]))

    with pytest.raises(ValueError):
        bandwidth.matrix[0, 0] = 10.0


def test_bandwidth_constructor_rejects_non_square_matrix() -> None:
    with pytest.raises(ValueError):
        Bandwidth(np.array([[1.0, 2.0, 3.0]]))


def test_bandwidth_multiplication_rejects_non_numeric_scalar() -> None:
    bandwidth = Bandwidth.from_value(1.0)

    with pytest.raises(TypeError):
        _ = bandwidth * "2.0"  # type: ignore[operator]


def test_bandwidth_from_std_for_one_dimensional_data_returns_one_by_one_matrix() -> None:
    data = np.array([1.0, 2.0, 4.0, 8.0])

    bandwidth = Bandwidth.from_std(data, factor=1.5)

    assert bandwidth.matrix.shape == (1, 1)
    assert isclose(bandwidth.matrix[0, 0], 1.5 * np.std(data, ddof=1))
