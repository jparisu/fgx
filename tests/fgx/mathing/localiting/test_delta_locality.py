from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting import DeltaLocality


def test_delta_locality_returns_one_for_identical_points_with_zero_tolerance() -> None:
    locality = DeltaLocality(0.0)
    point = np.array([1.0, 2.0, 3.0])

    assert locality.locality(point, point) == 1.0


def test_delta_locality_returns_one_within_tolerance() -> None:
    locality = DeltaLocality(0.5)
    point1 = np.array([0.0, 0.0])
    point2 = np.array([0.3, 0.4])

    assert locality.locality(point1, point2) == 1.0


def test_delta_locality_returns_zero_outside_tolerance() -> None:
    locality = DeltaLocality(0.5)
    point1 = np.array([0.0, 0.0])
    point2 = np.array([0.6, 0.0])

    assert locality.locality(point1, point2) == 0.0


def test_delta_locality_accepts_exact_tolerance_boundary() -> None:
    locality = DeltaLocality(5.0)
    point1 = np.array([0.0, 0.0, 0.0])
    point2 = np.array([3.0, 4.0, 0.0])

    assert locality.locality(point1, point2) == 1.0


def test_delta_locality_handles_multidimensional_points() -> None:
    locality = DeltaLocality(0.0)
    point1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    point2 = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert locality.locality(point1, point2) == 1.0


def test_delta_locality_rejects_negative_tolerance() -> None:
    with pytest.raises(ValueError):
        DeltaLocality(-0.01)


def test_delta_locality_aliases_match_locality() -> None:
    locality = DeltaLocality(0.1)
    point1 = np.array([1.0, 1.0])
    point2 = np.array([1.0, 1.0])

    expected = locality.locality(point1, point2)

    assert locality.apply(point1, point2) == expected
    assert locality(point1, point2) == expected


def test_delta_locality_min_and_max_values_are_binary() -> None:
    locality = DeltaLocality(1.0)

    assert locality.max_locality() == 1.0
    assert locality.min_locality() == 0.0


def test_delta_localities_flag_rows_within_tolerance() -> None:
    locality = DeltaLocality(0.5)
    references = np.array([[0.0, 0.0], [0.3, 0.4], [0.6, 0.0], [3.0, 4.0]])

    result = locality.localities(np.array([0.0, 0.0]), references)

    assert np.array_equal(result, [1.0, 1.0, 0.0, 0.0])


def test_delta_localities_match_scalar_locality() -> None:
    locality = DeltaLocality(1.0)
    references = np.random.default_rng(1).normal(size=(40, 3))
    point = np.array([0.1, -0.2, 0.3])

    expected = [locality.locality(point, row) for row in references]

    assert np.array_equal(locality.localities(point, references), expected)


def test_delta_localities_non_finite_rows_and_empty_input() -> None:
    locality = DeltaLocality(0.0)

    assert np.array_equal(
        locality.localities(np.array([1.0]), np.array([[1.0], [np.nan], [np.inf]])),
        [1.0, 0.0, 0.0],
    )
    assert locality.localities(np.array([1.0]), np.empty((0, 1))).shape == (0,)


def test_delta_localities_reject_mismatched_references() -> None:
    with pytest.raises(ValueError):
        DeltaLocality(0.1).localities(np.array([0.0, 1.0]), np.ones(3))


def test_delta_locality_default_value_is_one() -> None:
    assert DeltaLocality().value == 1.0


def test_delta_locality_returns_value_for_equal_points() -> None:
    locality = DeltaLocality(0.5, value=0.3)

    assert locality.locality(np.array([0.0, 0.0]), np.array([0.3, 0.4])) == 0.3
    assert locality.locality(np.array([0.0, 0.0]), np.array([0.6, 0.0])) == 0.0


def test_delta_localities_return_value_for_rows_within_tolerance() -> None:
    locality = DeltaLocality(0.5, value=0.25)
    references = np.array([[0.0, 0.0], [0.3, 0.4], [0.6, 0.0], [np.nan, 0.0]])

    result = locality.localities(np.array([0.0, 0.0]), references)

    assert np.array_equal(result, [0.25, 0.25, 0.0, 0.0])


def test_delta_locality_max_locality_is_value() -> None:
    locality = DeltaLocality(value=0.7)

    assert locality.max_locality() == 0.7
    assert locality.min_locality() == 0.0


def test_delta_locality_zero_value_gives_zero_everywhere() -> None:
    locality = DeltaLocality(value=0.0)
    point = np.array([1.0, 2.0])

    assert locality.locality(point, point) == 0.0
    assert np.array_equal(locality.localities(point, np.array([[1.0, 2.0]])), [0.0])


@pytest.mark.parametrize("value", [-0.1, 1.5, float("nan")])
def test_delta_locality_rejects_value_outside_unit_interval(value: float) -> None:
    with pytest.raises(ValueError):
        DeltaLocality(value=value)
