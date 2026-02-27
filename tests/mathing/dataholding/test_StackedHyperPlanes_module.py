import numpy as np
import pytest

from fgx.mathing.dataholding.Grid import Grid
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes


def _base() -> Grid:
    return Grid(grid=[np.array([0.0, 1.0]), np.array([10.0, 20.0])])


def test_stacked_hyperplanes_core_methods() -> None:
    base = _base()
    t1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    t2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    shp = StackedHyperPlanes(base=base, targets=[t1, t2])

    assert shp.check()
    assert shp.shape() == (2, 2, 2)
    assert shp.n_planes() == 2
    np.testing.assert_array_equal(shp[0], t1)

    with pytest.raises(ValueError, match="not set"):
        shp.get_plane_names()
    with pytest.raises(ValueError, match="not set"):
        shp.get_plane_name(0)
    with pytest.raises(ValueError, match="not set"):
        shp._plane_index_from_name("a")

    shp.set_plane_names(["first", "second"])
    assert shp.has_plane_names()
    assert shp.get_plane_names() == ["first", "second"]
    assert shp.get_plane_name(1) == "second"
    assert shp._plane_index_from_name("first") == 0
    np.testing.assert_array_equal(shp["second"], t2)

    hp = shp.get_hyperplane("first")
    assert hp.base is base
    np.testing.assert_array_equal(hp.target, t1)


def test_stacked_hyperplanes_validation_paths() -> None:
    base = _base()
    t1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    bad = np.array([1.0, 2.0])

    no_targets = StackedHyperPlanes(base=base, targets=[])
    assert not no_targets.check(throw=False)
    with pytest.raises(ValueError, match="At least one"):
        no_targets.check()

    shape_mismatch = StackedHyperPlanes(base=base, targets=[t1, bad])
    assert not shape_mismatch.check(throw=False)
    with pytest.raises(ValueError, match="must match"):
        shape_mismatch.check()

    name_len = StackedHyperPlanes(base=base, targets=[t1], plane_names=["a", "b"])
    assert not name_len.check(throw=False)

    name_dup = StackedHyperPlanes(base=base, targets=[t1, t1], plane_names=["a", "a"])
    assert not name_dup.check(throw=False)

    shp = StackedHyperPlanes(base=base, targets=[t1])
    with pytest.raises(ValueError, match="length"):
        shp.set_plane_names(["a", "b"])

    shp2 = StackedHyperPlanes(base=base, targets=[t1, t1.copy()])
    with pytest.raises(ValueError, match="unique"):
        shp2.set_plane_names(["a", "a"])

    shp.set_plane_names(["a"])
    with pytest.raises(KeyError, match="not found"):
        shp._plane_index_from_name("missing")
