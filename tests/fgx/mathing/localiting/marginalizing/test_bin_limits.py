from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting import silverman_bandwidth
from fgx.mathing.localiting.kerneling import Bandwidth
from fgx.mathing.localiting.marginalizing import BinLimits


def _example_data_2d() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 3.0],
            [2.0, 6.0],
            [3.0, 9.0],
        ]
    )


def test_from_bins_sets_same_breakpoint_count_per_dimension() -> None:
    bin_limits = BinLimits.from_bins(_example_data_2d(), n_bins=3)

    assert len(bin_limits.limits) == 2
    assert all(limits.size == 4 for limits in bin_limits.limits)


def test_from_bins_covers_data_range_per_dimension() -> None:
    data = _example_data_2d()

    bin_limits = BinLimits.from_bins(data, n_bins=3)

    assert bin_limits.limits[0][0] == pytest.approx(float(data[:, 0].min()))
    assert bin_limits.limits[0][-1] == pytest.approx(float(data[:, 0].max()))
    assert bin_limits.limits[1][0] == pytest.approx(float(data[:, 1].min()))
    assert bin_limits.limits[1][-1] == pytest.approx(float(data[:, 1].max()))


def test_from_bins_supports_single_bin_edge_case() -> None:
    bin_limits = BinLimits.from_bins(_example_data_2d(), n_bins=1)

    assert all(limits.size == 2 for limits in bin_limits.limits)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_from_bins_rejects_non_positive_bin_count(n_bins: int) -> None:
    with pytest.raises(ValueError):
        BinLimits.from_bins(_example_data_2d(), n_bins=n_bins)


def test_from_nbins_uses_requested_bins_per_dimension() -> None:
    bin_limits = BinLimits.from_nbins(_example_data_2d(), bins_per_dim=np.array([2, 4]))

    assert bin_limits.limits[0].size == 3
    assert bin_limits.limits[1].size == 5


def test_from_nbins_accepts_python_list_bin_counts() -> None:
    bin_limits = BinLimits.from_nbins(_example_data_2d(), bins_per_dim=[2, 3])

    assert [limits.size for limits in bin_limits.limits] == [3, 4]


def test_from_nbins_rejects_dimension_mismatch() -> None:
    with pytest.raises(ValueError):
        BinLimits.from_nbins(_example_data_2d(), bins_per_dim=np.array([2, 3, 4]))


def test_from_silverman_returns_positive_equal_width_bins_per_dimension() -> None:
    data = _example_data_2d()

    bin_limits = BinLimits.from_silverman(data)

    assert len(bin_limits.limits) == 2
    assert np.all(np.diff(bin_limits.limits[0]) > 0.0)
    assert np.all(np.diff(bin_limits.limits[1]) > 0.0)
    assert np.allclose(np.diff(bin_limits.limits[0]), np.diff(bin_limits.limits[0])[0])
    assert np.allclose(np.diff(bin_limits.limits[1]), np.diff(bin_limits.limits[1])[0])


def test_from_silverman_bins_covers_range_with_equal_width() -> None:
    data = np.linspace(2.0, 9.3, 60).reshape(-1, 1)

    bin_limits = BinLimits.from_silverman_bins(data)
    edges = bin_limits.limits[0]

    assert np.isclose(edges[0], 2.0)
    assert np.isclose(edges[-1], 9.3)
    assert np.allclose(np.diff(edges), np.diff(edges)[0])


def test_from_silverman_matches_bandwidth_diagonal_within_tolerance() -> None:
    data = _example_data_2d()

    bin_limits = BinLimits.from_silverman(data)
    bandwidth = Bandwidth.from_silverman(data, dimensions=1)

    widths = np.array([np.diff(limits)[0] for limits in bin_limits.limits])

    # BinLimits uses the univariate Silverman width (a standard deviation) of each
    # column directly as the bin width, while Bandwidth stores its square (a
    # variance) under the covariance convention, so the bin width matches the
    # effective univariate kernel bandwidth.
    assert np.allclose(widths, bandwidth.widths)


def test_from_silverman_repairs_only_the_constant_dimension() -> None:
    varying = np.linspace(0.0, 10.0, 40)
    data = np.column_stack([varying, np.full(40, 2.5), varying**2])

    bin_limits = BinLimits.from_silverman(data)
    alone = [BinLimits.from_silverman(data[:, [index]]).limits[0] for index in (0, 2)]

    assert np.array_equal(bin_limits.limits[1], np.array([2.0, 3.0]))
    assert np.array_equal(bin_limits.limits[0], alone[0])
    assert np.array_equal(bin_limits.limits[2], alone[1])


def test_from_silverman_bins_repairs_only_the_constant_dimension() -> None:
    varying = np.linspace(-3.0, 3.0, 50)
    data = np.column_stack([np.full(50, -1.0), varying])

    bin_limits = BinLimits.from_silverman_bins(data)

    assert np.array_equal(bin_limits.limits[0], np.array([-1.5, -0.5]))
    assert np.array_equal(
        bin_limits.limits[1], BinLimits.from_silverman_bins(varying.reshape(-1, 1)).limits[0]
    )
    assert bin_limits.limits[1].size > 2


def test_from_silverman_bins_uses_the_univariate_rule_for_every_column() -> None:
    data = np.column_stack([np.linspace(0.0, 9.0, 30), np.linspace(0.0, 9.0, 30)])
    width = silverman_bandwidth(data[:, 0])[0]

    bin_limits = BinLimits.from_silverman_bins(data)

    expected_bins = max(int(round(9.0 / width)), 1)
    assert [limits.size - 1 for limits in bin_limits.limits] == [expected_bins, expected_bins]


def test_from_silverman_bins_all_constant_columns_give_unit_bins() -> None:
    bin_limits = BinLimits.from_silverman_bins(np.full((5, 2), 4.0))

    assert all(np.array_equal(limits, [3.5, 4.5]) for limits in bin_limits.limits)


def test_from_silverman_bins_rejects_single_sample() -> None:
    with pytest.raises(ValueError):
        BinLimits.from_silverman_bins(np.array([[1.0, 2.0]]))


def test_from_silverman_rejects_non_finite_data() -> None:
    with pytest.raises(ValueError):
        BinLimits.from_silverman(np.array([[1.0], [np.nan], [2.0]]))
