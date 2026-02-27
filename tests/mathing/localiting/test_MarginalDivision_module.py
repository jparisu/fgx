import numpy as np
import pytest

from fgx.mathing.localiting.MarginalDivision import MarginalDivision


def test_marginal_division_all_methods() -> None:
    div = MarginalDivision(np.array([2.0, 0.0, 1.0]))

    assert len(div) == 2
    assert div.n_bins() == 2
    assert div.get_bin_index(-1.0) == 0
    assert div.get_bin_index(5.0) == 1
    assert div.get_bin_index(0.5) == 0
    assert div.get_bin_limits(0.5) == (0.0, 1.0)
    assert div[1] == (1.0, 2.0)
    assert list(div) == [(0.0, 1.0), (1.0, 2.0)]
    assert div.are_neighbors(0.2, 0.8)
    assert div(0.2, 0.8)


def test_marginal_division_constructors_and_errors() -> None:
    with pytest.raises(ValueError, match="at least two"):
        MarginalDivision(np.array([[1.0, 2.0]]))

    with pytest.raises(IndexError, match="out of range"):
        MarginalDivision(np.array([0.0, 1.0]))[2]

    with pytest.raises(ValueError, match="n_bins"):
        MarginalDivision.from_bins(n_bins=0, min_limit=0.0, max_limit=1.0)
    with pytest.raises(ValueError, match="greater"):
        MarginalDivision.from_bins(n_bins=1, min_limit=1.0, max_limit=1.0)

    fd = MarginalDivision.from_data(n_bins=2, data=np.array([1.0, 3.0]), padding=0.1)
    assert fd.n_bins() == 2

    by1 = MarginalDivision.by_proportion(data=np.array([0.0, 1.0, 2.0]), bin_width=0.5)
    assert by1.n_bins() >= 1

    by2 = MarginalDivision.by_proportion(data=np.array([0.0, 1.0, 2.0]), bin_width_std_proportion=1.0)
    assert by2.n_bins() >= 1

    by3 = MarginalDivision.by_proportion(data=np.array([0.0, 1.0, 2.0]), use_silverman=True)
    assert by3.n_bins() >= 1

    with pytest.raises(ValueError, match="Either bin_width"):
        MarginalDivision.by_proportion(data=np.array([0.0, 1.0]), use_silverman=False)

    with pytest.raises(ValueError, match="positive"):
        MarginalDivision.by_proportion(data=np.array([0.0, 1.0]), bin_width=0.0)

    with pytest.raises(ValueError, match="greater"):
        MarginalDivision.by_proportion(data=np.array([1.0, 1.0]), bin_width=0.5)
