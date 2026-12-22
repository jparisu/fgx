from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from fgx.mathing.localiting import silverman_bandwidth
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
    sample_count, dimension = data.shape
    factor = (4.0 / ((dimension + 2) * sample_count)) ** (1.0 / (dimension + 4))
    silverman_std = factor * np.std(data, axis=0, ddof=1)

    # Covariance convention: the diagonal holds the squared bandwidth (variance),
    # so the effective per-dimension standard deviation equals the Silverman value.
    assert np.allclose(np.diag(bandwidth.matrix), silverman_std**2)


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
    target_std = 2.0 * np.std(data, axis=0, ddof=1)

    # Diagonal entries are variances (squared bandwidths) under the covariance convention.
    assert np.allclose(np.diag(bandwidth.matrix), target_std**2)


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
    assert isclose(bandwidth.matrix[0, 0], (1.5 * np.std(data, ddof=1)) ** 2)


def test_bandwidth_inverse_and_determinant_match_numpy() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([2.0, 3.0, 4.0]))

    assert np.allclose(bandwidth.inverse, np.linalg.inv(bandwidth.matrix))
    assert isclose(bandwidth.determinant, float(np.linalg.det(bandwidth.matrix)))
    assert isclose(bandwidth.sqrt_determinant, np.sqrt(np.linalg.det(bandwidth.matrix)))


def test_bandwidth_inverse_is_cached_and_read_only() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.5, 2.5]))

    first = bandwidth.inverse
    assert bandwidth.inverse is first  # cached instance reused
    with pytest.raises(ValueError):
        first[0, 0] = 10.0


def test_silverman_bandwidth_is_scale_equivariant() -> None:
    # Regression test for the bandwidth-scale fix: the effective per-dimension
    # bandwidth (sqrt of the covariance diagonal) must scale linearly with the data.
    data = np.array([[0.0], [1.0], [2.0], [3.0], [5.0]])
    scale = 10.0

    base_std = np.sqrt(np.diag(Bandwidth.from_silverman(data).matrix))
    scaled_std = np.sqrt(np.diag(Bandwidth.from_silverman(scale * data).matrix))

    assert np.allclose(scaled_std, scale * base_std)


# ---------------------------------------------------------------------------
# from_silverman: dimensions and degenerate repair
# ---------------------------------------------------------------------------


def test_bandwidth_from_silverman_dimensions_override_matches_univariate_rule() -> None:
    data = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 4.0], [4.0, 9.0], [5.0, 2.0]])

    bandwidth = Bandwidth.from_silverman(data, dimensions=1)

    assert np.allclose(bandwidth.widths, silverman_bandwidth(data, dimensions=1))


def test_bandwidth_from_silverman_repairs_only_the_constant_dimension() -> None:
    varying = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 4.0], [4.0, 9.0], [5.0, 2.0]])
    data = np.column_stack([varying[:, 0], np.full(5, 7.0), varying[:, 1]])

    bandwidth = Bandwidth.from_silverman(data)
    expected = silverman_bandwidth(data)

    assert bandwidth.widths[1] == 1.0
    assert bandwidth.widths[0] == pytest.approx(expected[0])
    assert bandwidth.widths[2] == pytest.approx(expected[2])
    assert np.allclose(bandwidth.matrix, np.diag(np.diag(bandwidth.matrix)))


def test_bandwidth_from_silverman_all_constant_columns_gives_unit_widths() -> None:
    data = np.full((6, 2), 3.0)

    assert np.array_equal(Bandwidth.from_silverman(data).matrix, np.eye(2))


def test_bandwidth_from_silverman_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError):
        Bandwidth.from_silverman(np.array([0.0, 1.0, 2.0]), dimensions=0)


# ---------------------------------------------------------------------------
# from_widths / widths
# ---------------------------------------------------------------------------


def test_bandwidth_from_widths_squares_the_widths() -> None:
    bandwidth = Bandwidth.from_widths(np.array([0.5, 2.0]))

    assert np.array_equal(bandwidth.matrix, np.diag([0.25, 4.0]))


def test_bandwidth_from_widths_round_trips_through_widths() -> None:
    widths = np.array([0.3, 1.7, 4.2])

    assert np.allclose(Bandwidth.from_widths(widths).widths, widths)


def test_bandwidth_from_widths_accepts_a_scalar() -> None:
    bandwidth = Bandwidth.from_widths(3.0)  # type: ignore[arg-type]

    assert bandwidth.matrix.shape == (1, 1)
    assert bandwidth.matrix[0, 0] == 9.0


@pytest.mark.parametrize(
    "widths",
    [
        np.array([]),
        np.array([1.0, 0.0]),
        np.array([1.0, -2.0]),
        np.array([np.inf]),
        np.ones((2, 2)),
    ],
)
def test_bandwidth_from_widths_rejects_invalid_widths(widths: np.ndarray) -> None:
    with pytest.raises(ValueError):
        Bandwidth.from_widths(widths)


def test_bandwidth_widths_of_diagonal_matrix_are_square_roots() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([4.0, 9.0]))

    assert np.array_equal(bandwidth.widths, np.array([2.0, 3.0]))


def test_bandwidth_widths_scale_by_sqrt_of_multiplication_factor() -> None:
    bandwidth = Bandwidth.from_widths(np.array([1.0, 2.0])) * 4.0

    assert np.allclose(bandwidth.widths, np.array([2.0, 4.0]))


def test_bandwidth_widths_of_full_matrix_use_the_diagonal() -> None:
    bandwidth = Bandwidth(np.array([[4.0, 1.0], [1.0, 1.0]]))

    assert np.allclose(bandwidth.widths, np.array([2.0, 1.0]))


def test_bandwidth_widths_is_one_dimensional() -> None:
    assert Bandwidth.from_value(2.0).widths.shape == (1,)
