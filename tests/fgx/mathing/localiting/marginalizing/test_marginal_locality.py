from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting.marginalizing import (
    BinLimits,
    DimensionIndependence,
    Limits,
    MarginalLocality,
)


def _example_data_2d() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 3.0],
            [2.0, 6.0],
            [3.0, 9.0],
        ]
    )


def test_constructor_stores_configuration() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0]), np.array([0.0, 5.0, 10.0])],
        smoothness=0.25,
        dimension_independence=DimensionIndependence.ADDITION,
        limits=Limits.ZERO,
    )

    assert len(locality.bin_limits) == 2
    assert locality.smoothness == 0.25
    assert locality.dimension_independence == DimensionIndependence.ADDITION
    assert locality.limits == Limits.ZERO


def test_constructor_accepts_string_modes() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0]), np.array([0.0, 1.0])],
        smoothness=0.5,
        dimension_independence="multiplication",
        limits="extended",
    )

    assert locality.dimension_independence == DimensionIndependence.MULTIPLICATION
    assert locality.limits == Limits.EXTENDED


def test_constructor_accepts_bin_limits_instance() -> None:
    bin_limits = BinLimits(limits=[np.array([0.0, 1.0, 2.0]), np.array([0.0, 5.0, 10.0])])

    locality = MarginalLocality(
        bin_limits=bin_limits,
        smoothness=0.25,
        dimension_independence=DimensionIndependence.ADDITION,
        limits=Limits.ZERO,
    )

    assert len(locality.bin_limits) == 2
    assert locality.bin_limits[0][0] == pytest.approx(0.0)
    assert locality.bin_limits[1][-1] == pytest.approx(10.0)


@pytest.mark.parametrize("smoothness", [-0.1, 1.1])
def test_constructor_rejects_smoothness_outside_unit_interval(smoothness: float) -> None:
    with pytest.raises(ValueError):
        MarginalLocality(
            bin_limits=[np.array([0.0, 1.0])],
            smoothness=smoothness,
        )


@pytest.mark.parametrize("dimension_independence", ["sum", "avg", "invalid"])
def test_constructor_rejects_invalid_dimension_independence(
    dimension_independence: str,
) -> None:
    with pytest.raises(ValueError):
        MarginalLocality(
            bin_limits=[np.array([0.0, 1.0])],
            dimension_independence=dimension_independence,
        )


@pytest.mark.parametrize("limits", ["clip", "nearest", "invalid"])
def test_constructor_rejects_invalid_limits(limits: str) -> None:
    with pytest.raises(ValueError):
        MarginalLocality(bin_limits=[np.array([0.0, 1.0])], limits=limits)


def test_from_bins_sets_same_bin_count_per_dimension() -> None:
    locality = MarginalLocality.from_bins(_example_data_2d(), n_bins=3)

    assert len(locality.bin_limits) == 2
    assert all(limits.size == 4 for limits in locality.bin_limits)


def test_from_bins_covers_data_range_per_dimension() -> None:
    data = _example_data_2d()
    locality = MarginalLocality.from_bins(data, n_bins=3)

    assert locality.bin_limits[0][0] == pytest.approx(float(data[:, 0].min()))
    assert locality.bin_limits[0][-1] == pytest.approx(float(data[:, 0].max()))
    assert locality.bin_limits[1][0] == pytest.approx(float(data[:, 1].min()))
    assert locality.bin_limits[1][-1] == pytest.approx(float(data[:, 1].max()))


def test_from_bins_supports_single_bin_edge_case() -> None:
    locality = MarginalLocality.from_bins(_example_data_2d(), n_bins=1)

    assert all(limits.size == 2 for limits in locality.bin_limits)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_from_bins_rejects_non_positive_bin_count(n_bins: int) -> None:
    with pytest.raises(ValueError):
        MarginalLocality.from_bins(_example_data_2d(), n_bins=n_bins)


def test_from_nbins_uses_requested_bins_per_dimension() -> None:
    locality = MarginalLocality.from_nbins(_example_data_2d(), bins_per_dim=np.array([2, 4]))

    assert locality.bin_limits[0].size == 3
    assert locality.bin_limits[1].size == 5


def test_from_nbins_accepts_python_list_bin_counts() -> None:
    locality = MarginalLocality.from_nbins(_example_data_2d(), bins_per_dim=[2, 3])

    assert [limits.size for limits in locality.bin_limits] == [3, 4]


def test_from_nbins_rejects_dimension_mismatch() -> None:
    with pytest.raises(ValueError):
        MarginalLocality.from_nbins(_example_data_2d(), bins_per_dim=np.array([2, 3, 4]))


def test_from_nbins_rejects_non_positive_bins() -> None:
    with pytest.raises(ValueError):
        MarginalLocality.from_nbins(_example_data_2d(), bins_per_dim=np.array([2, 0]))


def test_from_distance_approximates_requested_widths() -> None:
    data = _example_data_2d()
    distance = np.array([1.1, 2.9])

    locality = MarginalLocality.from_distance(data, distance=distance)

    width_0 = np.diff(locality.bin_limits[0])
    width_1 = np.diff(locality.bin_limits[1])
    expected_n0 = int(np.ceil((data[:, 0].max() - data[:, 0].min()) / distance[0]))
    expected_n1 = int(np.ceil((data[:, 1].max() - data[:, 1].min()) / distance[1]))

    assert locality.bin_limits[0].size == expected_n0 + 1
    assert locality.bin_limits[1].size == expected_n1 + 1
    assert np.allclose(width_0, width_0[0])
    assert np.allclose(width_1, width_1[0])


def test_from_distance_handles_distance_larger_than_range() -> None:
    data = _example_data_2d()
    locality = MarginalLocality.from_distance(data, distance=np.array([10.0, 25.0]))

    assert [limits.size for limits in locality.bin_limits] == [2, 2]


def test_from_distance_rejects_non_positive_distance() -> None:
    with pytest.raises(ValueError):
        MarginalLocality.from_distance(_example_data_2d(), distance=np.array([1.0, 0.0]))


def test_from_bin_limits_uses_breakpoints_from_bin_limits() -> None:
    bin_limits = BinLimits(limits=[np.array([0.0, 1.0, 2.0]), np.array([0.0, 5.0, 10.0])])

    locality = MarginalLocality.from_bin_limits(
        bin_limits=bin_limits,
        smoothness=0.25,
        dimension_independence=DimensionIndependence.ADDITION,
        limits=Limits.LAST,
    )

    assert len(locality.bin_limits) == 2
    assert np.array_equal(locality.bin_limits[0], np.array([0.0, 1.0, 2.0]))
    assert locality.smoothness == pytest.approx(0.25)
    assert locality.dimension_independence == DimensionIndependence.ADDITION
    assert locality.limits == Limits.LAST


def test_smoothness_returns_one_in_same_bin() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.2,
    )

    assert locality.locality(np.array([0.2]), np.array([0.7])) == 1.0


def test_smoothness_returns_configured_value_for_different_bins() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.2,
    )

    assert locality.locality(np.array([0.2]), np.array([1.7])) == pytest.approx(0.2)


def test_dimension_independence_addition_returns_mean() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])],
        smoothness=0.25,
        dimension_independence=DimensionIndependence.ADDITION,
    )

    value = locality.locality(np.array([0.25, 0.25]), np.array([0.75, 1.75]))

    assert value == pytest.approx((1.0 + 0.25) / 2.0)


def test_dimension_independence_multiplication_returns_product() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])],
        smoothness=0.25,
        dimension_independence=DimensionIndependence.MULTIPLICATION,
    )

    value = locality.locality(np.array([0.25, 0.25]), np.array([0.75, 1.75]))

    assert value == pytest.approx(1.0 * 0.25)


def test_limits_zero_returns_zero_for_out_of_range_points() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.3,
        limits=Limits.ZERO,
    )

    assert locality.locality(np.array([-0.5]), np.array([0.2])) == 0.0
    assert locality.locality(np.array([2.5]), np.array([0.2])) == 0.0


def test_limits_last_clamps_out_of_range_to_nearest_boundary_bin() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.4,
        limits=Limits.LAST,
    )

    out_left = locality.locality(np.array([-10.0]), np.array([0.2]))
    boundary_left = locality.locality(np.array([0.0]), np.array([0.2]))
    out_right = locality.locality(np.array([10.0]), np.array([1.9]))
    boundary_right = locality.locality(np.array([2.0]), np.array([1.9]))

    assert out_left == boundary_left
    assert out_right == boundary_right


def test_limits_extended_same_virtual_bin_returns_one() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.1,
        limits=Limits.EXTENDED,
    )

    assert locality.locality(np.array([-0.2]), np.array([-0.8])) == 1.0


def test_limits_extended_different_virtual_bins_return_smoothness() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.1,
        limits=Limits.EXTENDED,
    )

    assert locality.locality(np.array([-0.2]), np.array([-1.8])) == pytest.approx(0.1)


def test_apply_and_call_alias_match_locality() -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0, 2.0])],
        smoothness=0.3,
    )
    point1 = np.array([0.2])
    point2 = np.array([1.2])

    expected = locality.locality(point1, point2)

    assert locality.apply(point1, point2) == expected
    assert locality(point1, point2) == expected


@pytest.mark.parametrize(
    ("dimension_independence", "limits"),
    [
        (DimensionIndependence.ADDITION, Limits.ZERO),
        (DimensionIndependence.ADDITION, Limits.LAST),
        (DimensionIndependence.ADDITION, Limits.EXTENDED),
        (DimensionIndependence.MULTIPLICATION, Limits.ZERO),
        (DimensionIndependence.MULTIPLICATION, Limits.LAST),
        (DimensionIndependence.MULTIPLICATION, Limits.EXTENDED),
    ],
)
def test_multidimensional_inputs_support_all_parameter_combinations(
    dimension_independence: DimensionIndependence,
    limits: Limits,
) -> None:
    locality = MarginalLocality(
        bin_limits=[
            np.array([0.0, 1.0, 2.0]),
            np.array([-1.0, 0.0, 1.0]),
            np.array([10.0, 15.0, 20.0]),
        ],
        smoothness=0.2,
        dimension_independence=dimension_independence,
        limits=limits,
    )

    value = locality.locality(np.array([0.5, -0.5, 12.0]), np.array([1.5, -0.1, 18.0]))

    assert np.isfinite(value)
    assert locality.min_locality() <= value <= locality.max_locality()


def test_max_locality_is_always_one() -> None:
    addition = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0])],
        smoothness=0.7,
        dimension_independence=DimensionIndependence.ADDITION,
    )
    multiplication = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0])],
        smoothness=0.7,
        dimension_independence=DimensionIndependence.MULTIPLICATION,
    )

    assert addition.max_locality() == 1.0
    assert multiplication.max_locality() == 1.0


def test_min_locality_depends_on_dimension_mode() -> None:
    addition = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0])],
        smoothness=0.7,
        dimension_independence=DimensionIndependence.ADDITION,
    )
    multiplication = MarginalLocality(
        bin_limits=[np.array([0.0, 1.0])],
        smoothness=0.7,
        dimension_independence=DimensionIndependence.MULTIPLICATION,
    )

    assert addition.min_locality() == pytest.approx(0.7)
    assert multiplication.min_locality() == 0.0


# ---------------------------------------------------------------------------
# localities (vectorized)
# ---------------------------------------------------------------------------


def _reference_grid() -> np.ndarray:
    values = np.array([-1.0, 0.0, 0.4, 1.0, 1.5, 2.0, 2.6, np.nan])
    first, second = np.meshgrid(values, values[::-1])
    return np.column_stack([first.ravel(), second.ravel()])


@pytest.mark.parametrize("limits_mode", list(Limits))
@pytest.mark.parametrize("dimension_mode", list(DimensionIndependence))
@pytest.mark.parametrize("smoothness", [0.0, 0.3])
def test_localities_match_the_scalar_locality_row_by_row(
    limits_mode: Limits, dimension_mode: DimensionIndependence, smoothness: float
) -> None:
    locality = MarginalLocality(
        bin_limits=[np.array([0.0, 0.5, 1.0, 1.5, 2.0]), np.array([0.0, 1.0, 2.0])],
        smoothness=smoothness,
        dimension_independence=dimension_mode,
        limits=limits_mode,
    )
    references = _reference_grid()

    for point in (np.array([0.7, 1.2]), np.array([2.2, -0.3]), np.array([1.0, 2.0])):
        expected = [locality.locality(point, row) for row in references]

        assert np.allclose(locality.localities(point, references), expected)


def test_localities_multiplication_is_the_m_pdp_bin_indicator() -> None:
    locality = MarginalLocality.from_bin_limits(
        BinLimits([np.array([0.0, 1.0, 2.0, 3.0])]), dimension_independence="multiplication"
    )
    references = np.array([[0.2], [0.9], [1.1], [2.5], [3.5]])

    weights = locality.localities(np.array([0.5]), references)

    assert np.array_equal(weights, [1.0, 1.0, 0.0, 0.0, 0.0])


def test_localities_with_empty_references_return_empty_array() -> None:
    locality = MarginalLocality.from_bins(_example_data_2d(), n_bins=2)

    result = locality.localities(np.array([0.5, 0.5]), np.empty((0, 2)))

    assert result.shape == (0,)


def test_localities_point_without_bin_gives_zero_everywhere() -> None:
    locality = MarginalLocality.from_bins(_example_data_2d(), n_bins=2, smoothness=0.5)

    result = locality.localities(np.array([10.0, 0.5]), _example_data_2d())

    assert np.array_equal(result, np.zeros(4))


def test_localities_accept_one_dimensional_references_for_univariate_bins() -> None:
    locality = MarginalLocality([np.array([0.0, 1.0, 2.0])])

    result = locality.localities(np.array([0.5]), np.array([0.1, 1.5, 0.9]))

    assert np.array_equal(result, [1.0, 0.0, 1.0])


def test_localities_reject_point_dimension_mismatch() -> None:
    locality = MarginalLocality.from_bins(_example_data_2d(), n_bins=2)

    with pytest.raises(ValueError):
        locality.localities(np.array([0.5]), _example_data_2d())


def test_localities_reject_reference_dimension_mismatch() -> None:
    locality = MarginalLocality.from_bins(_example_data_2d(), n_bins=2)

    with pytest.raises(ValueError):
        locality.localities(np.array([0.5, 0.5]), np.ones((3, 3)))


def test_locality_of_nan_coordinate_is_zero() -> None:
    locality = MarginalLocality([np.array([0.0, 1.0, 2.0])], smoothness=0.5, limits=Limits.LAST)

    assert locality.locality(np.array([np.nan]), np.array([0.5])) == 0.0
    assert locality.locality(np.array([0.5]), np.array([np.nan])) == 0.0


def test_dimension_is_the_number_of_bin_dimensions() -> None:
    locality = MarginalLocality([np.array([0.0, 1.0]), np.array([0.0, 2.0, 4.0])])

    assert locality.dimension == 2
