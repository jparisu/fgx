from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from fgx.mathing.localiting import silverman_bandwidth


def _paper_silverman(data: np.ndarray, dimension: int) -> np.ndarray:
    """Return the paper rule h_j = (4 / ((d + 2) n)) ** (1 / (d + 4)) * s_j."""
    sample_count = data.shape[0]
    factor = (4.0 / ((dimension + 2) * sample_count)) ** (1.0 / (dimension + 4))
    return factor * np.std(data, axis=0, ddof=1)


def test_silverman_bandwidth_returns_positive_values_per_dimension() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 3.0],
            [2.0, 5.0],
            [3.0, 7.0],
        ]
    )

    bandwidth = silverman_bandwidth(data)

    assert bandwidth.shape == (2,)
    assert np.all(bandwidth > 0.0)


def test_silverman_bandwidth_default_dimension_is_the_number_of_columns() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ]
    )

    assert np.allclose(silverman_bandwidth(data), _paper_silverman(data, dimension=2))


def test_silverman_bandwidth_dimensions_one_applies_the_univariate_rule_per_column() -> None:
    data = np.array([[0.0, 5.0], [1.0, 1.0], [3.0, 2.0], [7.0, 9.0], [2.0, 0.5]])

    widths = silverman_bandwidth(data, dimensions=1)

    assert np.allclose(widths, _paper_silverman(data, dimension=1))
    assert np.allclose(widths[1], silverman_bandwidth(data[:, 1]))


def test_silverman_bandwidth_univariate_factor_approximates_1_06() -> None:
    data = np.linspace(0.0, 1.0, 500)

    ratio = silverman_bandwidth(data)[0] / (1.06 * np.std(data, ddof=1) * 500 ** (-0.2))

    assert ratio == pytest.approx((4.0 / 3.0) ** 0.2 / 1.06)
    assert abs(ratio - 1.0) < 1e-3


def test_silverman_bandwidth_supports_one_dimensional_input() -> None:
    data = np.array([1.0, 2.0, 4.0, 8.0])

    bandwidth = silverman_bandwidth(data)

    assert bandwidth.shape == (1,)
    assert isclose(bandwidth[0], (4.0 / (3.0 * 4.0)) ** 0.2 * np.std(data, ddof=1))


def test_silverman_bandwidth_constant_column_is_exactly_zero() -> None:
    data = np.column_stack([np.linspace(0.0, 1.0, 7), np.full(7, 0.1), np.full(7, 0.3)])

    widths = silverman_bandwidth(data)

    assert widths[0] > 0.0
    assert widths[1] == 0.0
    assert widths[2] == 0.0


def test_silverman_bandwidth_minimum_of_two_samples() -> None:
    widths = silverman_bandwidth(np.array([0.0, 2.0]))

    assert widths[0] == pytest.approx((4.0 / 6.0) ** 0.2 * np.sqrt(2.0))


def test_silverman_bandwidth_rejects_single_sample_data() -> None:
    with pytest.raises(ValueError):
        silverman_bandwidth(np.array([[1.0, 2.0]]))


def test_silverman_bandwidth_rejects_non_finite_data() -> None:
    with pytest.raises(ValueError):
        silverman_bandwidth(np.array([0.0, np.nan, 1.0]))


@pytest.mark.parametrize("dimensions", [0, -2])
def test_silverman_bandwidth_rejects_non_positive_dimensions(dimensions: int) -> None:
    with pytest.raises(ValueError):
        silverman_bandwidth(np.array([0.0, 1.0, 2.0]), dimensions=dimensions)


@pytest.mark.parametrize("dimensions", [1.0, True, "2"])
def test_silverman_bandwidth_rejects_non_integer_dimensions(dimensions: object) -> None:
    with pytest.raises(TypeError):
        silverman_bandwidth(np.array([0.0, 1.0, 2.0]), dimensions=dimensions)  # type: ignore[arg-type]
