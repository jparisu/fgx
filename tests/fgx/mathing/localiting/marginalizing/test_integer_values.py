from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting.marginalizing import MAX_INTEGER_VALUES, integer_values


def test_integer_values_fill_the_range_of_an_integer_column() -> None:
    np.testing.assert_array_equal(integer_values(np.array([3, 1, 5, 1])), [1, 2, 3, 4, 5])


def test_integer_values_accept_whole_floats() -> None:
    np.testing.assert_array_equal(integer_values(np.array([-1.0, 1.0])), [-1.0, 0.0, 1.0])


def test_integer_values_reject_fractions_and_long_ranges() -> None:
    assert integer_values(np.array([0.5, 1.0])) is None
    assert integer_values(np.arange(MAX_INTEGER_VALUES + 1)) is None


def test_integer_values_limit_is_inclusive_edge_case() -> None:
    assert integer_values(np.arange(MAX_INTEGER_VALUES)).size == MAX_INTEGER_VALUES
    assert integer_values(np.array([4, 6]), max_count=3).size == 3
    np.testing.assert_array_equal(integer_values(np.array([7, 7])), [7.0])


@pytest.mark.parametrize(
    ("values", "max_count"),
    [(np.array([]), 10), (np.ones((2, 2)), 10), (np.array([1.0, np.nan]), 10), (np.ones(2), 0)],
)
def test_integer_values_reject_invalid_input(values: np.ndarray, max_count: int) -> None:
    with pytest.raises(ValueError):
        integer_values(values, max_count=max_count)


def test_a_measurement_in_whole_units_is_not_studied_value_by_value() -> None:
    flipper_length_mm = np.arange(172.0, 232.0)  # penguins: 60 whole millimetres
    months = np.arange(1.0, 13.0)

    assert integer_values(flipper_length_mm) is None
    np.testing.assert_array_equal(integer_values(months), months)
