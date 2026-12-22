"""Unit tests for the package-private surfacing helpers (3D curtains)."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing._surfacing._shared import curtain_mesh, curtain_polygons

NAN = float("nan")


def test_curtain_polygons_closed_outline() -> None:
    (outline,) = curtain_polygons(np.array([0.0, 1.0]), np.array([0.5, 0.7]), baseline=0.0)
    np.testing.assert_array_equal(outline, [[0.0, 0.5], [1.0, 0.7], [1.0, 0.0], [0.0, 0.0]])


def test_curtain_polygons_split_at_nan() -> None:
    polygons = curtain_polygons(np.arange(5.0), np.array([1.0, 1.0, NAN, 1.0, 1.0]), 0.0)
    assert [outline[:, 0].tolist() for outline in polygons] == [[0, 1, 1, 0], [3, 4, 4, 3]]


def test_curtain_polygons_single_point_is_degenerate() -> None:
    (outline,) = curtain_polygons(np.array([2.0]), np.array([0.3]), baseline=0.1)
    assert outline.tolist() == [[2.0, 0.3], [2.0, 0.1], [2.0, 0.1]]


def test_curtain_polygons_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        curtain_polygons(np.arange(3.0), np.zeros(2), 0.0)


def test_curtain_mesh_two_triangles_per_quad() -> None:
    us, zs, i, j, k = curtain_mesh(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 1.0]), 0.0)
    assert us.tolist() == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    assert zs.tolist() == [0.0, 1.0, 0.0, 2.0, 0.0, 1.0]
    assert (i.tolist(), j.tolist(), k.tolist()) == ([0, 0, 2, 2], [2, 3, 4, 5], [3, 1, 5, 3])


def test_curtain_mesh_runs_do_not_connect() -> None:
    us, _, i, j, k = curtain_mesh(np.arange(5.0), np.array([1.0, 1.0, NAN, 1.0, 1.0]), 0.0)
    assert us.tolist() == [0.0, 0.0, 1.0, 1.0, 3.0, 3.0, 4.0, 4.0]
    # The second run's triangles only use its own vertices (4..7).
    assert min(i[2:].tolist() + j[2:].tolist() + k[2:].tolist()) == 4


def test_curtain_mesh_all_nan_is_empty() -> None:
    us, zs, i, j, k = curtain_mesh(np.zeros(2), np.full(2, NAN), 0.0)
    assert us.size == zs.size == i.size == j.size == k.size == 0


def test_curtain_mesh_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        curtain_mesh(np.arange(3.0), np.zeros(2), 0.0)
