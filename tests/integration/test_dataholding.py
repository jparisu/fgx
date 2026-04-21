from __future__ import annotations

import pytest
import numpy as np

from fgx.mathing.dataholding import Grid, HyperPlane


def test_grid_and_hyperplane_are_importable_from_public_module() -> None:
    assert Grid.__name__ == "Grid"
    assert HyperPlane.__name__ == "HyperPlane"


def test_full_workflow_integer_keys() -> None:
    g = Grid([np.linspace(0.0, 1.0, 4), np.linspace(0.0, 2.0, 5)])
    assert g.dim() == 2
    assert g.shape() == (4, 5)
    hs = HyperPlane.from_function(g, lambda x, y: x ** 2 + y ** 2)
    assert hs.dim() == 2
    assert hs.shape() == (4, 5)
    x0, y0 = g.point(0, 0)
    assert hs.get(0, 0) == pytest.approx(x0 ** 2 + y0 ** 2)


def test_full_workflow_named_keys() -> None:
    g = Grid({"lon": np.linspace(-180.0, 180.0, 7), "lat": np.linspace(-90.0, 90.0, 5)})
    assert g.keys() == ("lon", "lat")
    assert g.dim() == 2
    lons = g.get("lon")
    lats = g.get("lat")
    assert len(lons) == 7
    assert len(lats) == 5


def test_hyperplane_from_function_and_direct_access_agree() -> None:
    g = Grid([np.arange(3.0), np.arange(3.0)])
    hs = HyperPlane.from_function(g, lambda x, y: x - y)
    for i in range(3):
        for j in range(3):
            coords = g.point(i, j)
            expected = coords[0] - coords[1]
            assert hs[i, j] == pytest.approx(expected)


def test_hyperplane_values_independent_of_grid_mutation() -> None:
    ax = np.array([0.0, 1.0, 2.0])
    g = Grid([ax, np.array([0.0, 1.0])])
    values = np.ones((3, 2))
    hs = HyperPlane(g, values)
    # Mutating the original array should not affect stored values
    ax[0] = 99.0
    assert hs.get(0, 0) == pytest.approx(1.0)


def test_3d_hyperplane_workflow() -> None:
    g = Grid([np.arange(2.0), np.arange(3.0), np.arange(4.0)])
    hs = HyperPlane.from_function(g, lambda x, y, z: x + y + z)
    assert hs.shape() == (2, 3, 4)
    assert hs[1, 2, 3] == pytest.approx(1.0 + 2.0 + 3.0)
