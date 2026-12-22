"""Unit tests for the package-private spanning helpers."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.elementing.spanning._shared import band_polygons

NAN = float("nan")


def test_band_polygons_closed_outline() -> None:
    xs, ys = band_polygons(np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(xs, [0.0, 1.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(ys, [1.0, 2.0, 0.0, 0.0, 1.0])


def test_band_polygons_one_polygon_per_finite_run() -> None:
    x = np.arange(5.0)
    xs, _ = band_polygons(x, np.zeros(5), np.array([1.0, 1.0, NAN, 1.0, 1.0]))
    np.testing.assert_array_equal(xs, [0, 1, 1, 0, 0, NAN, 3, 4, 4, 3, 3])


def test_band_polygons_isolated_point_is_dropped() -> None:
    xs, ys = band_polygons(np.arange(3.0), np.zeros(3), np.array([1.0, NAN, 1.0]))
    assert xs.size == 0 and ys.size == 0


def test_band_polygons_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        band_polygons(np.arange(3.0), np.zeros(2), np.ones(3))
