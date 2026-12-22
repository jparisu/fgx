from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    DegeneratedKernel,
    GaussianKernel,
)


def _island_kernel(smoothing: float = 0.1) -> CategoricalKernel:
    return CategoricalKernel(
        GaussianKernel(Bandwidth.from_value(1.0)), levels=[3], lambdas=[smoothing]
    )


def _mixed_kernel(smoothing: float = 0.1) -> CategoricalKernel:
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0])))
    return CategoricalKernel(inner, levels=[None, 3], lambdas=[None, smoothing])


# --- construction -----------------------------------------------------------


def test_init_exposes_kernel_levels_lambdas_and_bandwidth() -> None:
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0])))
    kernel = CategoricalKernel(inner, levels=[None, 3], lambdas=[None, 0.1])

    assert isinstance(kernel, DegeneratedKernel)
    assert kernel.kernel is inner
    assert kernel.levels == (None, 3)
    assert kernel.lambdas == (None, 0.1)
    assert kernel.bandwidth is inner.bandwidth


def test_init_accepts_all_continuous_dimensions() -> None:
    kernel = CategoricalKernel(GaussianKernel(Bandwidth.from_value(1.0)), [None], [None])

    assert kernel.levels == (None,)
    assert kernel.lambdas == (None,)


def test_init_rejects_non_kernel() -> None:
    with pytest.raises(TypeError):
        CategoricalKernel("gaussian", levels=[3], lambdas=[0.1])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("levels", "lambdas"),
    [([3, None], [0.1, None]), ([3], [0.1, None]), ([3], [None]), ([None], [0.1])],
)
def test_init_rejects_mismatched_levels_and_lambdas(
    levels: list[int | None], lambdas: list[float | None]
) -> None:
    with pytest.raises(ValueError):
        CategoricalKernel(GaussianKernel(Bandwidth.from_value(1.0)), levels, lambdas)


@pytest.mark.parametrize(("level", "smoothing"), [(1, 0.0), (3, -0.1), (3, 0.7), (2, 0.6)])
def test_init_rejects_out_of_range_values(level: int, smoothing: float) -> None:
    with pytest.raises(ValueError):
        CategoricalKernel(GaussianKernel(Bandwidth.from_value(1.0)), [level], [smoothing])


@pytest.mark.parametrize(("level", "smoothing"), [(3.0, 0.1), (True, 0.1), (3, "0.1")])
def test_init_rejects_invalid_types(level: object, smoothing: object) -> None:
    with pytest.raises(TypeError):
        CategoricalKernel(
            GaussianKernel(Bandwidth.from_value(1.0)),
            [level],  # type: ignore[list-item]
            [smoothing],  # type: ignore[list-item]
        )


# --- locality ---------------------------------------------------------------


def test_locality_same_category_is_scaled_by_one_minus_lambda() -> None:
    kernel = _island_kernel(0.1)
    inner_max = GaussianKernel(Bandwidth.from_value(1.0)).max_locality()

    assert isclose(kernel.locality(np.array([1.0]), np.array([1.0])), 0.9 * inner_max)


def test_locality_other_category_is_scaled_by_lambda_over_gamma_minus_one() -> None:
    kernel = _island_kernel(0.1)
    inner_max = GaussianKernel(Bandwidth.from_value(1.0)).max_locality()

    near = kernel.locality(np.array([0.0]), np.array([1.0]))
    far = kernel.locality(np.array([0.0]), np.array([2.0]))

    assert isclose(near, 0.05 * inner_max)
    assert isclose(far, near)


def test_locality_multiplies_continuous_kernel_and_categorical_factor() -> None:
    kernel = _mixed_kernel(0.1)
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0])))

    value = kernel.locality(np.array([0.5, 2.0]), np.array([1.5, 0.0]))
    expected = inner.locality(np.array([0.5, 0.0]), np.array([1.5, 0.0])) * 0.05

    assert isclose(value, expected)


def test_locality_zero_lambda_is_indicator() -> None:
    kernel = _island_kernel(0.0)

    assert kernel.locality(np.array([0.0]), np.array([1.0])) == 0.0
    assert kernel.locality(np.array([1.0]), np.array([1.0])) > 0.0


def test_locality_maximal_lambda_weighs_every_category_equally() -> None:
    kernel = _island_kernel(2.0 / 3.0)

    same = kernel.locality(np.array([0.0]), np.array([0.0]))
    other = kernel.locality(np.array([0.0]), np.array([2.0]))

    assert isclose(same, other)


def test_locality_non_finite_category_returns_min_locality() -> None:
    kernel = _island_kernel(0.1)

    assert kernel.locality(np.array([np.nan]), np.array([1.0])) == kernel.min_locality()


def test_locality_forwards_bandwidth_override() -> None:
    kernel = _mixed_kernel(0.1)
    override = Bandwidth.from_diagonal(np.array([9.0, 1.0]))
    inner = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0])))

    value = kernel.locality(np.array([0.0, 1.0]), np.array([1.0, 1.0]), override)
    expected = inner.locality(np.array([0.0, 0.0]), np.array([1.0, 0.0]), override) * 0.9

    assert isclose(value, expected)


def test_locality_rejects_shape_mismatch() -> None:
    kernel = _mixed_kernel()

    with pytest.raises(ValueError):
        kernel.locality(np.array([0.0, 1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        kernel.locality(np.array([0.0]), np.array([0.0]))


# --- localities -------------------------------------------------------------


def test_localities_matches_locality_row_by_row() -> None:
    kernel = _mixed_kernel(0.2)
    point = np.array([0.3, 1.0])
    references = np.array([[0.3, 1.0], [1.0, 0.0], [-0.5, 2.0], [2.0, 1.0]])

    values = kernel.localities(point, references)
    expected = [kernel.locality(row, point) for row in references]

    np.testing.assert_allclose(values, expected)


def test_localities_composes_with_cyclic_kernel() -> None:
    cyclic = CyclicKernel(
        GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0]))), periods=[12.0, None]
    )
    kernel = CategoricalKernel(cyclic, levels=[None, 3], lambdas=[None, 0.1])
    point = np.array([1.0, 0.0])
    references = np.array([[12.0, 0.0], [2.0, 0.0]])

    values = kernel.localities(point, references)

    assert isclose(values[0], values[1])


def test_localities_non_finite_category_returns_min_locality() -> None:
    kernel = _island_kernel(0.1)

    values = kernel.localities(np.array([0.0]), np.array([[np.nan], [0.0]]))

    assert values[0] == kernel.min_locality()
    assert values[1] > 0.0


def test_localities_rejects_wrong_reference_shape() -> None:
    kernel = _mixed_kernel()

    with pytest.raises(ValueError):
        kernel.localities(np.array([0.0, 1.0]), np.zeros((2, 3)))


# --- marginal and bounds ----------------------------------------------------


def test_marginal_keeps_categorical_dimension() -> None:
    marginal = _mixed_kernel(0.1).marginal(1)

    assert isinstance(marginal, CategoricalKernel)
    assert marginal.levels == (3,)
    assert marginal.lambdas == (0.1,)
    assert marginal.bandwidth.matrix.shape == (1, 1)


def test_marginal_keeps_continuous_dimension() -> None:
    marginal = _mixed_kernel(0.1).marginal(0)

    assert marginal.levels == (None,)
    assert isclose(
        marginal.locality(np.array([0.0]), np.array([1.0])),
        GaussianKernel(Bandwidth.from_value(1.0)).locality(np.array([0.0]), np.array([1.0])),
    )


def test_marginal_rejects_out_of_range_dimension() -> None:
    with pytest.raises(ValueError):
        _mixed_kernel().marginal(2)


def test_max_and_min_locality_bound_every_value() -> None:
    kernel = _island_kernel(0.1)
    inner = GaussianKernel(Bandwidth.from_value(1.0))

    assert isclose(kernel.max_locality(), 0.9 * inner.max_locality())
    assert isclose(kernel.min_locality(), 0.05 * inner.min_locality())
    for other in (0.0, 1.0, 2.0):
        value = kernel.locality(np.array([0.0]), np.array([other]))
        assert kernel.min_locality() <= value <= kernel.max_locality()
