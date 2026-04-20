from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting import UniformLocality


def test_uniform_locality_returns_constant_for_distinct_points() -> None:
    locality = UniformLocality(0.25)

    assert locality.locality(np.array([0.0]), np.array([1.0])) == 0.25


def test_uniform_locality_returns_constant_for_identical_points() -> None:
    locality = UniformLocality(0.25)
    point = np.array([1.0, 2.0, 3.0])

    assert locality.locality(point, point) == 0.25


def test_uniform_locality_handles_multidimensional_points() -> None:
    locality = UniformLocality(0.75)
    point1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    point2 = np.array([[9.0, 8.0], [7.0, 6.0]])

    assert locality.locality(point1, point2) == 0.75


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_uniform_locality_accepts_boundary_values(value: float) -> None:
    locality = UniformLocality(value)

    assert locality.locality(np.array([0.0]), np.array([1.0])) == value
    assert locality.max_locality() == value
    assert locality.min_locality() == value


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_uniform_locality_rejects_values_outside_unit_interval(value: float) -> None:
    with pytest.raises(ValueError):
        UniformLocality(value)


def test_uniform_locality_aliases_match_locality() -> None:
    locality = UniformLocality(0.4)
    point1 = np.array([1.0, 2.0])
    point2 = np.array([2.0, 1.0])

    expected = locality.locality(point1, point2)

    assert locality.apply(point1, point2) == expected
    assert locality(point1, point2) == expected

