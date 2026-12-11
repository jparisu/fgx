"""Unit tests for the FeatureDistributionBox KDE line."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.explaining.FeatureDistributionBox import FeatureDistributionBox, _kde_curve
from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, GaussianKernel
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

MONTHS = np.repeat(np.arange(1.0, 13.0), 5)


def test_kde_curve_default_uses_library_silverman_gaussian() -> None:
    data = np.array([0.0, 1.0, 1.5, 3.0, 4.0])
    expected_kernel = GaussianKernel(Bandwidth.from_silverman(data.reshape(-1, 1)))

    grid, density = _kde_curve(data, 0.0, 4.0, n_points=9)

    expected = KDEDistribution(data.reshape(-1, 1), expected_kernel).pdfs(np.asarray(grid))
    np.testing.assert_allclose(density, expected)


def test_kde_curve_uses_given_kernel() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(0.25))

    grid, density = _kde_curve(np.array([0.0, 2.0]), -1.0, 3.0, n_points=5, kernel=kernel)

    expected = KDEDistribution(np.array([[0.0], [2.0]]), kernel).pdfs(np.asarray(grid))
    np.testing.assert_allclose(density, expected)


def test_kde_curve_cyclic_kernel_has_no_dip_at_the_ends() -> None:
    linear = GaussianKernel(Bandwidth.from_value(1.5))
    cyclic = CyclicKernel(linear, periods=[12.0])

    _, flat = _kde_curve(MONTHS, 1.0, 12.0, n_points=12, kernel=cyclic)
    _, dipped = _kde_curve(MONTHS, 1.0, 12.0, n_points=12, kernel=linear)

    # Uniform months on a cycle -> same density everywhere, JAN and DEC included.
    np.testing.assert_allclose(flat, flat[5], rtol=1e-3)
    assert dipped[0] < 0.8 * dipped[5]


def test_kde_curve_constant_data_falls_back_to_unit_bandwidth() -> None:
    grid, density = _kde_curve(np.array([2.0, 2.0, 2.0]), 1.0, 3.0, n_points=3)

    expected = GaussianKernel(Bandwidth.from_value(1.0)).locality(np.array([2.0]), np.array([2.0]))
    assert grid[1] == pytest.approx(2.0)
    assert density[1] == pytest.approx(expected)


def test_kde_curve_rejects_kernel_of_wrong_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))

    with pytest.raises(ValueError):
        _kde_curve(np.array([0.0, 1.0]), kernel=kernel)


def test_render_accepts_pdf_kernel_param() -> None:
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    canvas = MatplotlibCanvas(ax)
    kernel = CyclicKernel(GaussianKernel(Bandwidth.from_value(1.5)), periods=[12.0])

    FeatureDistributionBox().render(
        list(MONTHS), canvas, "matplotlib", params={"pdf": True, "pdf_kernel": kernel}
    )

    assert len(canvas.ax().lines) >= 1
