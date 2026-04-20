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

