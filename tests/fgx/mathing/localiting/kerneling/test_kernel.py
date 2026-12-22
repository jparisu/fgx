from __future__ import annotations

from abc import ABC
from math import exp, isclose, pi, sqrt

import numpy as np
import pytest

from fgx.mathing.localiting import Locality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    EpanechnikovKernel,
    GaussianKernel,
    Kernel,
    TriangularKernel,
    UniformKernel,
)


def test_kernel_is_locality_abstract_base_class() -> None:
    assert issubclass(Kernel, Locality)
    assert issubclass(Kernel, ABC)


def test_kernel_cannot_be_instantiated_without_apply_implementation() -> None:
    with pytest.raises(TypeError):
        Kernel(Bandwidth.from_value(1.0))


def test_kernel_locality_uses_explicit_bandwidth_override() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))
    point1 = np.array([0.0])
    point2 = np.array([2.0])

    default_value = kernel.locality(point1, point2)
    override_value = kernel.locality(point1, point2, bandwidth=Bandwidth.from_value(4.0))

    assert override_value > default_value


def test_kernel_locality_at_zero_distance_uses_explicit_bandwidth_override() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))
    point = np.array([1.0])
    override_bandwidth = Bandwidth.from_value(4.0)
    expected = (1.0 / sqrt(2.0 * pi)) / 2.0

    assert isclose(kernel.locality(point, point, bandwidth=override_bandwidth), expected)


@pytest.mark.parametrize(
    ("kernel_type", "expected"),
    [
        (GaussianKernel, 1.0 / sqrt(2.0 * pi)),
        (EpanechnikovKernel, 0.75),
        (UniformKernel, 0.5),
        (TriangularKernel, 1.0),
    ],
)
def test_kernel_locality_at_zero_distance_returns_max_locality(
    kernel_type: type[Kernel], expected: float
) -> None:
    kernel = kernel_type(Bandwidth(np.array([[1.0]])))
    point = np.array([1.0])

    assert isclose(kernel.locality(point, point), expected)
    assert isclose(kernel.max_locality(), expected)


@pytest.mark.parametrize(
    ("kernel", "expected"),
    [
        (GaussianKernel(Bandwidth.from_value(4.0)), (1.0 / sqrt(2.0 * pi)) / 2.0),
        (EpanechnikovKernel(Bandwidth.from_value(4.0)), 0.75 / 2.0),
        (UniformKernel(Bandwidth.from_value(4.0)), 0.5 / 2.0),
        (TriangularKernel(Bandwidth.from_value(4.0)), 1.0 / 2.0),
    ],
)
def test_kernel_max_locality_is_scaled_by_bandwidth(kernel: Kernel, expected: float) -> None:
    assert isclose(kernel.max_locality(), expected)


@pytest.mark.parametrize(
    "kernel_type",
    [
        GaussianKernel,
        EpanechnikovKernel,
        UniformKernel,
        TriangularKernel,
    ],
)
def test_kernel_locality_at_large_distance_approaches_min_locality(
    kernel_type: type[Kernel],
) -> None:
    kernel = kernel_type(Bandwidth(np.array([[1.0]])))
    point1 = np.array([0.0])
    point2 = np.array([1_000_000.0])

    value = kernel.locality(point1, point2)

    assert isclose(value, kernel.min_locality(), abs_tol=1e-12)


def test_gaussian_kernel_matches_known_analytic_value() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))
    point1 = np.array([0.0])
    point2 = np.array([1.0])
    expected = exp(-0.5) / sqrt(2.0 * pi)

    assert isclose(kernel.locality(point1, point2), expected)


def test_epanechnikov_kernel_matches_known_analytic_value() -> None:
    kernel = EpanechnikovKernel(Bandwidth.from_value(1.0))
    point1 = np.array([0.0])
    point2 = np.array([0.5])
    expected = 0.75 * (1.0 - 0.5**2)

    assert isclose(kernel.locality(point1, point2), expected)


def test_uniform_kernel_matches_known_analytic_value() -> None:
    kernel = UniformKernel(Bandwidth.from_value(1.0))
    point1 = np.array([0.0])
    point2 = np.array([0.8])

    assert isclose(kernel.locality(point1, point2), 0.5)


def test_triangular_kernel_matches_known_analytic_value() -> None:
    kernel = TriangularKernel(Bandwidth.from_value(1.0))
    point1 = np.array([0.0])
    point2 = np.array([0.25])

    assert isclose(kernel.locality(point1, point2), 0.75)


@pytest.mark.parametrize(
    "kernel_type",
    [
        GaussianKernel,
        EpanechnikovKernel,
        UniformKernel,
        TriangularKernel,
    ],
)
def test_kernel_aliases_match_locality(kernel_type: type[Kernel]) -> None:
    kernel = kernel_type(Bandwidth(np.array([[1.0]])))
    point1 = np.array([0.0])
    point2 = np.array([0.5])

    expected = kernel.locality(point1, point2)

    assert kernel.apply(point1, point2) == expected
    assert kernel(point1, point2) == expected


def test_kernel_supports_full_bandwidth_matrix_for_multidimensional_points() -> None:
    bandwidth = Bandwidth(np.array([[2.0, 1.0], [1.0, 2.0]]))
    kernel = GaussianKernel(bandwidth)
    point1 = np.array([0.0, 0.0])
    point2 = np.array([1.0, 1.0])
    inverse = np.linalg.inv(bandwidth.matrix)
    normalization = 1.0 / sqrt(np.linalg.det(bandwidth.matrix))
    difference = point1 - point2
    expected_distance = sqrt(float(difference.T @ inverse @ difference))
    expected = normalization * exp(-(expected_distance**2) / 2.0) / sqrt(2.0 * pi)

    assert isclose(kernel.locality(point1, point2), expected)


def test_kernel_max_locality_uses_full_bandwidth_matrix_determinant() -> None:
    bandwidth = Bandwidth(np.array([[2.0, 1.0], [1.0, 2.0]]))
    kernel = GaussianKernel(bandwidth)
    expected = (1.0 / sqrt(2.0 * pi)) / sqrt(np.linalg.det(bandwidth.matrix))

    assert isclose(kernel.max_locality(), expected)


def test_kernel_locality_rejects_points_with_different_shapes() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))

    with pytest.raises(ValueError):
        kernel.locality(np.array([0.0]), np.array([0.0, 1.0]))


def test_kernel_locality_rejects_incompatible_bandwidth_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))

    with pytest.raises(ValueError):
        kernel.locality(np.array([0.0]), np.array([1.0]))


def test_localities_matches_scalar_locality_row_by_row() -> None:
    point = np.array([0.4, -0.2])
    references = np.array([[0.4, -0.2], [1.0, 1.0], [-2.0, 3.0], [0.5, -0.1]])
    bandwidth = Bandwidth.from_diagonal(np.array([0.5, 2.0]))

    # Covers the fast vectorized path (GaussianKernel._apply_array) and the
    # elementwise fallback (_apply_array on the other kernels), plus the
    # identical-point edge case in the first reference row.
    for kernel in (
        GaussianKernel(bandwidth),
        EpanechnikovKernel(bandwidth),
        TriangularKernel(bandwidth),
        UniformKernel(bandwidth),
    ):
        expected = np.array([kernel.locality(point, row) for row in references])

        assert np.allclose(kernel.localities(point, references), expected)


# --- marginal ---------------------------------------------------------------


def test_marginal_keeps_type_and_selects_diagonal_entry() -> None:
    kernel = EpanechnikovKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0, 9.0])))

    marginal = kernel.marginal(1)

    assert type(marginal) is EpanechnikovKernel
    np.testing.assert_allclose(marginal.bandwidth.matrix, [[4.0]])


def test_marginal_equals_one_dimensional_kernel() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([2.0, 3.0])))
    expected = GaussianKernel(Bandwidth.from_value(3.0))

    marginal = kernel.marginal(1)

    assert isclose(
        marginal.locality(np.array([0.0]), np.array([1.5])),
        expected.locality(np.array([0.0]), np.array([1.5])),
    )


def test_marginal_of_one_dimensional_kernel_is_equivalent() -> None:
    kernel = TriangularKernel(Bandwidth.from_value(2.0))

    marginal = kernel.marginal(0)

    assert marginal is not kernel
    np.testing.assert_allclose(marginal.bandwidth.matrix, kernel.bandwidth.matrix)


def test_marginal_rejects_out_of_range_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))

    with pytest.raises(ValueError):
        kernel.marginal(2)
    with pytest.raises(ValueError):
        kernel.marginal(-1)


def test_marginal_rejects_non_integer_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))

    with pytest.raises(TypeError):
        kernel.marginal(0.0)  # type: ignore[arg-type]
