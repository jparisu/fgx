from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CyclicKernel,
    DegeneratedKernel,
    EpanechnikovKernel,
    GaussianKernel,
    NormalizedGaussianKernel,
)


def _month_kernel() -> CyclicKernel:
    return CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[12.0])


# --- construction -----------------------------------------------------------


def test_init_exposes_kernel_periods_and_bandwidth() -> None:
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0])))
    kernel = CyclicKernel(inner, periods=[None, 12])

    assert isinstance(kernel, DegeneratedKernel)
    assert kernel.kernel is inner
    assert kernel.periods == (None, 12.0)
    assert kernel.bandwidth is inner.bandwidth


def test_init_accepts_all_linear_periods() -> None:
    kernel = CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[None])

    assert kernel.periods == (None,)


def test_init_rejects_non_kernel() -> None:
    with pytest.raises(TypeError):
        CyclicKernel("gaussian", periods=[12.0])  # type: ignore[arg-type]


def test_init_rejects_wrong_number_of_periods() -> None:
    with pytest.raises(ValueError):
        CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[12.0, None])


@pytest.mark.parametrize("period", [0.0, -12.0, float("inf"), float("nan")])
def test_init_rejects_invalid_period_values(period: float) -> None:
    with pytest.raises(ValueError):
        CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[period])


@pytest.mark.parametrize("period", ["12", True])
def test_init_rejects_invalid_period_types(period: object) -> None:
    with pytest.raises(TypeError):
        CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[period])  # type: ignore[list-item]


# --- locality ---------------------------------------------------------------


def test_locality_wraps_january_and_december_to_distance_one() -> None:
    kernel = _month_kernel()
    inner = kernel.kernel

    january_december = kernel.locality(np.array([1.0]), np.array([12.0]))
    january_february = kernel.locality(np.array([1.0]), np.array([2.0]))

    assert isclose(january_december, january_february)
    assert isclose(january_december, inner.locality(np.array([0.0]), np.array([1.0])))


def test_locality_keeps_linear_dimensions_unchanged() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 4.0]))
    inner = GaussianKernel(bandwidth)
    kernel = CyclicKernel(inner, periods=[None, 12.0])
    point1 = np.array([0.0, 1.0])
    point2 = np.array([10.0, 12.0])

    expected = inner.locality(np.array([0.0, 0.0]), np.array([10.0, 1.0]))

    assert isclose(kernel.locality(point1, point2), expected)


def test_locality_matches_inner_kernel_when_no_dimension_is_cyclic() -> None:
    inner = EpanechnikovKernel(Bandwidth.from_value(3.0))
    kernel = CyclicKernel(inner, periods=[None])

    assert isclose(
        kernel.locality(np.array([0.0]), np.array([2.0])),
        inner.locality(np.array([0.0]), np.array([2.0])),
    )


def test_locality_is_symmetric_and_maximal_at_half_period() -> None:
    kernel = _month_kernel()
    forward = kernel.locality(np.array([0.0]), np.array([6.0]))
    backward = kernel.locality(np.array([6.0]), np.array([0.0]))
    beyond = kernel.locality(np.array([0.0]), np.array([7.0]))

    assert isclose(forward, backward)
    # Past half a period the shortest way goes the other side: 7 -> distance 5.
    assert beyond > forward
    assert isclose(beyond, kernel.locality(np.array([0.0]), np.array([5.0])))


def test_locality_identical_points_across_periods_is_max() -> None:
    kernel = _month_kernel()

    assert isclose(kernel.locality(np.array([1.0]), np.array([25.0])), kernel.max_locality())


def test_locality_non_finite_point_returns_min() -> None:
    kernel = _month_kernel()

    assert kernel.locality(np.array([np.inf]), np.array([1.0])) == kernel.min_locality()
    assert kernel.locality(np.array([np.nan]), np.array([1.0])) == kernel.min_locality()


def test_locality_uses_normalized_inner_kernel() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 1.0]))
    inner = NormalizedGaussianKernel(bandwidth)
    kernel = CyclicKernel(inner, periods=[12.0, None])

    expected = inner.locality(np.array([0.0, 0.0]), np.array([1.0, 0.5]))

    assert isclose(kernel.locality(np.array([12.0, 0.0]), np.array([1.0, 0.5])), expected)


def test_locality_bandwidth_override_is_forwarded() -> None:
    kernel = _month_kernel()
    wide = Bandwidth.from_value(9.0)

    overridden = kernel.locality(np.array([1.0]), np.array([12.0]), bandwidth=wide)

    assert isclose(overridden, kernel.kernel.locality(np.array([0.0]), np.array([1.0]), wide))
    assert not isclose(overridden, kernel.locality(np.array([1.0]), np.array([12.0])))


def test_locality_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        _month_kernel().locality(np.array([1.0]), np.array([1.0, 2.0]))


def test_locality_rejects_wrong_dimension() -> None:
    with pytest.raises(ValueError):
        _month_kernel().locality(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


# --- localities -------------------------------------------------------------


def test_localities_match_locality_row_by_row() -> None:
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([2.0, 4.0])))
    kernel = CyclicKernel(inner, periods=[None, 12.0])
    point = np.array([0.5, 1.0])
    references = np.array([[0.0, 12.0], [1.0, 6.0], [3.0, 7.0], [0.5, 1.0]])

    vectorized = kernel.localities(point, references)
    expected = [kernel.locality(row, point) for row in references]

    np.testing.assert_allclose(vectorized, expected)


def test_localities_one_dimensional_references() -> None:
    kernel = _month_kernel()

    values = kernel.localities(np.array([1.0]), np.array([12.0, 2.0, 7.0]))

    assert values.shape == (3,)
    assert isclose(values[0], values[1])


def test_localities_non_finite_rows_return_min() -> None:
    kernel = _month_kernel()

    values = kernel.localities(np.array([1.0]), np.array([[np.nan], [2.0]]))

    assert values[0] == kernel.min_locality()
    assert values[1] > kernel.min_locality()


def test_localities_rejects_wrong_reference_dimension() -> None:
    with pytest.raises(ValueError):
        _month_kernel().localities(np.array([1.0]), np.zeros((3, 2)))


# --- bounds -----------------------------------------------------------------


def test_max_and_min_locality_match_inner_kernel() -> None:
    inner = GaussianKernel(Bandwidth.from_value(2.0))
    kernel = CyclicKernel(inner, periods=[24.0])

    assert kernel.max_locality() == inner.max_locality()
    assert kernel.min_locality() == inner.min_locality()


# --- marginal ---------------------------------------------------------------


def test_marginal_keeps_period_of_cyclic_dimension() -> None:
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 2.0])))
    kernel = CyclicKernel(inner, periods=[None, 12.0])

    marginal = kernel.marginal(1)

    assert isinstance(marginal, CyclicKernel)
    assert marginal.periods == (12.0,)
    np.testing.assert_allclose(marginal.bandwidth.matrix, [[2.0]])
    assert isclose(
        marginal.locality(np.array([1.0]), np.array([12.0])),
        marginal.locality(np.array([1.0]), np.array([2.0])),
    )


def test_marginal_of_linear_dimension_stays_linear() -> None:
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 2.0])))
    kernel = CyclicKernel(inner, periods=[None, 12.0])

    marginal = kernel.marginal(0)

    assert marginal.periods == (None,)
    assert isclose(
        marginal.locality(np.array([0.0]), np.array([1.0])),
        inner.marginal(0).locality(np.array([0.0]), np.array([1.0])),
    )


def test_marginal_rejects_out_of_range_dimension() -> None:
    with pytest.raises(ValueError):
        _month_kernel().marginal(1)
