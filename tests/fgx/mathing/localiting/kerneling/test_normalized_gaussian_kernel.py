from __future__ import annotations

from math import isclose, pi, sqrt

import numpy as np

from fgx.mathing.localiting import Locality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    DegeneratedKernel,
    GaussianKernel,
    Kernel,
    NormalizedGaussianKernel,
)


def test_kernel_taxonomy_relationships() -> None:
    assert issubclass(DegeneratedKernel, Locality)
    assert issubclass(Kernel, DegeneratedKernel)
    assert issubclass(NormalizedGaussianKernel, Kernel)
    # Concrete kernels are degenerated (weighting) kernels, not normalized ones.
    assert issubclass(GaussianKernel, DegeneratedKernel)
    assert not issubclass(GaussianKernel, Kernel)


def test_normalized_equals_degenerate_in_one_dimension() -> None:
    bandwidth = Bandwidth.from_value(2.0)
    point1 = np.array([0.0])
    point2 = np.array([1.0])

    normalized = NormalizedGaussianKernel(bandwidth).locality(point1, point2)
    degenerated = GaussianKernel(bandwidth).locality(point1, point2)

    assert isclose(normalized, degenerated)


def test_normalized_scales_degenerate_by_constant_in_two_dimensions() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 4.0]))
    point1 = np.array([0.0, 0.0])
    point2 = np.array([0.5, 1.0])

    normalized = NormalizedGaussianKernel(bandwidth).locality(point1, point2)
    degenerated = GaussianKernel(bandwidth).locality(point1, point2)

    # Extra factor (2*pi)^(-(d-1)/2) with d = 2.
    assert isclose(normalized, degenerated * (2.0 * pi) ** (-0.5))


def test_max_locality_is_normalized_in_two_dimensions() -> None:
    bandwidth = Bandwidth.from_diagonal(np.array([1.0, 4.0]))
    kernel = NormalizedGaussianKernel(bandwidth)
    determinant = float(np.linalg.det(bandwidth.matrix))

    # Peak of a normalized 2-D Gaussian density: (2*pi)^(-d/2) * |H|^(-1/2).
    expected = (2.0 * pi) ** (-1.0) / sqrt(determinant)

    assert isclose(kernel.max_locality(), expected)


def test_normalized_gaussian_density_integrates_to_one_in_two_dimensions() -> None:
    kernel = NormalizedGaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))
    center = np.array([0.0, 0.0])

    axis = np.linspace(-5.0, 5.0, 121)
    step = float(axis[1] - axis[0])
    total = sum(kernel.locality(np.array([x, y]), center) for x in axis for y in axis)
    integral = total * step * step

    assert abs(integral - 1.0) < 1e-2
