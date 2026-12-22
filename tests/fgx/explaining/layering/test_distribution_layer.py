"""Tests for the DistributionLayer: the feature histogram, rug, density and K lines."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.collections import PathCollection

from fgx.coring import ExplanationContext
from fgx.explaining.layering import DistributionLayer
from fgx.explaining.layering.DistributionLayer import _kde_curve
from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, GaussianKernel
from fgx.visualizing import MatplotlibPanel, PlotlyPanel

MONTHS = np.repeat(np.arange(1.0, 13.0), 5)


def _bar_heights(panel: MatplotlibPanel) -> list[float]:
    return [patch.get_height() for patch in panel.ax().patches]


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def test_distribution_counts_every_row_and_adds_a_rug(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer().draw(regression, mpl_panel)
    assert sum(_bar_heights(mpl_panel)) == pytest.approx(40)
    rugs = [item for item in mpl_panel.ax().collections if isinstance(item, PathCollection)]
    assert len(rugs[0].get_offsets()) == 40


def test_distribution_leaves_headroom_above_the_tallest_bar(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"top_space_factor": 0.5, "rug": False}).draw(regression, mpl_panel)
    assert mpl_panel.ax().get_ylim() == pytest.approx((0.0, 2.0 * max(_bar_heights(mpl_panel))))


def test_distribution_pdf_turns_the_bars_into_a_density(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"pdf": True, "bins": 4}).draw(regression, mpl_panel)
    area = sum(patch.get_height() * patch.get_width() for patch in mpl_panel.ax().patches)
    assert area == pytest.approx(1.0)
    assert len(mpl_panel.ax().lines) == 1


def test_distribution_relative_k_line_peaks_at_the_tallest_bar(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    layer = DistributionLayer(params={"reliability": True, "reliability_units": "relative"})
    layer.draw(regression, mpl_panel)
    line = mpl_panel.ax().lines[-1]
    assert max(line.get_ydata()) == pytest.approx(max(_bar_heights(mpl_panel)))


def test_distribution_auto_units_count_for_a_kernel(
    regression: ExplanationContext, plotly_panel: PlotlyPanel
) -> None:
    DistributionLayer(params={"reliability": True}).draw(regression, plotly_panel)
    line = plotly_panel.fig().data[-1]
    assert max(line.y) > 1.0  # K times the bin width: an expected count, not K / max K


def test_distribution_categorical_draws_one_bar_per_category_edge_case(
    categorical_regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"reliability": True}).draw(categorical_regression, mpl_panel)
    bars = [height for height in _bar_heights(mpl_panel) if height > 0]
    assert bars == [3.0, 1.0, 2.0]  # a, b, c
    assert len(mpl_panel.ax().lines) == 0  # no K line for categories
    assert len(mpl_panel.ax().collections) == 0  # and no rug


def test_distribution_count_units_need_a_kernel(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    layer = DistributionLayer("uniform", {"reliability": True, "reliability_units": "count"})
    with pytest.raises(ValueError, match="kernel"):
        layer.draw(regression, mpl_panel)


def test_distribution_rejects_unknown_units(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="reliability_units"):
        DistributionLayer(params={"reliability_units": "percent"}).draw(regression, mpl_panel)


# ---------------------------------------------------------------------------
# Density line
# ---------------------------------------------------------------------------


def test_kde_curve_default_uses_library_silverman_gaussian() -> None:
    data = np.array([0.0, 1.0, 1.5, 3.0, 4.0])
    expected_kernel = GaussianKernel(Bandwidth.from_silverman(data.reshape(-1, 1)))
    grid, density = _kde_curve(data, 0.0, 4.0, n_points=9)
    expected = KDEDistribution(data.reshape(-1, 1), expected_kernel).pdfs(np.asarray(grid))
    np.testing.assert_allclose(density, expected)


def test_kde_curve_cyclic_kernel_has_no_dip_at_the_ends() -> None:
    linear = GaussianKernel(Bandwidth.from_value(1.5))
    cyclic = CyclicKernel(linear, periods=[12.0])
    _, flat = _kde_curve(MONTHS, 1.0, 12.0, n_points=12, kernel=cyclic)
    _, dipped = _kde_curve(MONTHS, 1.0, 12.0, n_points=12, kernel=linear)
    # Uniform months on a cycle -> same density everywhere, JAN and DEC included.
    np.testing.assert_allclose(flat, flat[5], rtol=1e-3)
    assert dipped[0] < 0.8 * dipped[5]


def test_kde_curve_constant_data_falls_back_to_unit_bandwidth_edge_case() -> None:
    grid, density = _kde_curve(np.array([2.0, 2.0, 2.0]), 1.0, 3.0, n_points=3)
    expected = GaussianKernel(Bandwidth.from_value(1.0)).locality(np.array([2.0]), np.array([2.0]))
    assert grid[1] == pytest.approx(2.0)
    assert density[1] == pytest.approx(expected)


def test_kde_curve_rejects_kernel_of_wrong_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))
    with pytest.raises(ValueError):
        _kde_curve(np.array([0.0, 1.0]), 0.0, 1.0, kernel=kernel)
