import numpy as np
import pytest

from fgx.mathing.dataholding.Grid import Grid
from fgx.mathing.dataholding.HyperPlane import HyperPlane


def test_hyperplane_methods() -> None:
    base = Grid(grid=[np.array([0.0, 1.0]), np.array([10.0, 20.0])])
    target = np.array([[1.0, 2.0], [3.0, 4.0]])

    hp = HyperPlane(base=base, target=target)

    assert hp.check()
    assert hp.shape() == (2, 2)
    np.testing.assert_array_equal(hp[0], np.array([1.0, 2.0]))
    assert hp.max() == 4.0
    assert hp.min() == 1.0


def test_hyperplane_check_errors() -> None:
    bad_base = Grid(grid=[np.array([[1.0, 2.0]])])
    hp1 = HyperPlane(base=bad_base, target=np.array([[1.0, 2.0]]))
    assert not hp1.check(throw=False)

    base = Grid(grid=[np.array([0.0, 1.0]), np.array([2.0, 3.0])])
    hp2 = HyperPlane(base=base, target=np.array([1.0, 2.0]))
    assert not hp2.check(throw=False)

    with pytest.raises(ValueError, match="compatible"):
        hp2.check()
