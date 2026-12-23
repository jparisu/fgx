"""Tests for the DistributionLayer: the feature histogram, rug, density and K lines."""

from __future__ import annotations

import matplotlib.pyplot as plt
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


def test_distribution_centres_one_bar_on_each_integer(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"fade_outside": False}).draw(month, mpl_panel)
    lefts = sorted(patch.get_x() for patch in mpl_panel.ax().patches)
    np.testing.assert_allclose(lefts, np.arange(0.5, 12.0, 1.0))
    assert _bar_heights(mpl_panel) == [4.0] * 12


def test_distribution_pdf_is_drawn_at_the_feature_values(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"pdf": True}).draw(month, mpl_panel)
    np.testing.assert_array_equal(mpl_panel.ax().lines[0].get_xdata(), np.arange(1.0, 13.0))


def test_distribution_relative_puts_the_tallest_bar_at_one(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"relative": True, "fade_outside": False}).draw(month, mpl_panel)
    assert _bar_heights(mpl_panel) == pytest.approx([1.0] * 12)


def test_distribution_relative_keeps_the_proportions_of_bars_and_lines(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    params = {"pdf": True, "reliability": True, "reliability_units": "count"}
    DistributionLayer(params=params).draw(regression, mpl_panel)
    absolute = _bar_heights(mpl_panel)
    absolute_lines = [line.get_ydata() for line in mpl_panel.ax().lines]
    mpl_panel.ax().clear()
    DistributionLayer(params={**params, "relative": True}).draw(regression, mpl_panel)
    relative = _bar_heights(mpl_panel)
    relative_lines = [line.get_ydata() for line in mpl_panel.ax().lines]
    peak = max(max(absolute), *(float(np.max(y)) for y in absolute_lines))
    np.testing.assert_allclose(relative, np.asarray(absolute) / peak)
    for before, after in zip(absolute_lines, relative_lines, strict=True):
        np.testing.assert_allclose(after, np.asarray(before) / peak)
    assert max(max(relative), *(float(np.max(y)) for y in relative_lines)) == pytest.approx(1.0)
    DistributionLayer(params={**params, "relative": True}).draw(regression, plotly_panel)
    np.testing.assert_allclose(plotly_panel.fig().data[0].y, relative)


def test_distribution_relative_categories_edge_case(
    categorical_regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"relative": True}).draw(categorical_regression, mpl_panel)
    heights = [height for height in _bar_heights(mpl_panel) if height > 0.0]
    assert max(heights) == pytest.approx(1.0)


def test_distribution_rejects_relative_with_unknown_units(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    with pytest.raises(ValueError, match="reliability_units"):
        DistributionLayer(params={"relative": True, "reliability_units": "x"}).draw(
            regression, mpl_panel
        )


def _bar_parts(panel: MatplotlibPanel) -> list[tuple[float, float, bool, float]]:
    """Return ``(start, end, dashed, face alpha)`` of every drawn bar, left to right."""
    return sorted(
        (
            patch.get_x(),
            patch.get_x() + patch.get_width(),
            patch.get_linestyle() != "solid",
            patch.get_facecolor()[3],
        )
        for patch in panel.ax().patches
        if patch.get_height() > 0.0
    )


def test_distribution_fades_the_bar_parts_outside_the_feature_values(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer().draw(month, mpl_panel)
    parts = _bar_parts(mpl_panel)
    faded = [(start, end) for start, end, dashed, _ in parts if dashed]
    assert faded == [(0.5, 1.0), (12.0, 12.5)]
    assert all(alpha == pytest.approx(0.35, abs=1 / 255) for _, _, dashed, alpha in parts if dashed)
    solid = [(start, end) for start, end, dashed, _ in parts if not dashed]
    assert solid[0][0] == 1.0 and solid[-1][1] == 12.0


def test_distribution_fade_outside_can_be_turned_off(
    month: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    DistributionLayer(params={"fade_outside": False}).draw(month, mpl_panel)
    parts = _bar_parts(mpl_panel)
    assert not any(dashed for _, _, dashed, _ in parts)
    assert parts[0][0] == 0.5 and parts[-1][1] == 12.5


def test_distribution_fades_nothing_when_the_bars_fit_the_feature_values_edge_case(
    regression: ExplanationContext, categorical_regression: ExplanationContext
) -> None:
    for context in (regression, categorical_regression):
        figure, axes = plt.subplots()
        DistributionLayer().draw(context, MatplotlibPanel(axes))
        assert {patch.get_linestyle() for patch in axes.patches} == {"solid"}
        plt.close(figure)


def test_distribution_rejects_an_unknown_param() -> None:
    with pytest.raises(ValueError):
        DistributionLayer(params={"fade_outsides": False})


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
    grid = np.linspace(0.0, 4.0, 9)
    density = _kde_curve(data, grid)
    expected = KDEDistribution(data.reshape(-1, 1), expected_kernel).pdfs(grid)
    np.testing.assert_allclose(density, expected)


def test_kde_curve_cyclic_kernel_has_no_dip_at_the_ends() -> None:
    linear = GaussianKernel(Bandwidth.from_value(1.5))
    cyclic = CyclicKernel(linear, periods=[12.0])
    months = np.arange(1.0, 13.0)
    flat = _kde_curve(MONTHS, months, kernel=cyclic)
    dipped = _kde_curve(MONTHS, months, kernel=linear)
    # Uniform months on a cycle -> same density everywhere, JAN and DEC included.
    np.testing.assert_allclose(flat, flat[5], rtol=1e-3)
    assert dipped[0] < 0.8 * dipped[5]


def test_kde_curve_constant_data_falls_back_to_unit_bandwidth_edge_case() -> None:
    density = _kde_curve(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    expected = GaussianKernel(Bandwidth.from_value(1.0)).locality(np.array([2.0]), np.array([2.0]))
    assert density[1] == pytest.approx(expected)


def test_kde_curve_rejects_kernel_of_wrong_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))
    with pytest.raises(ValueError):
        _kde_curve(np.array([0.0, 1.0]), np.array([0.0, 1.0]), kernel=kernel)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


def test_check_passes_with_the_reliability_line(regression: ExplanationContext) -> None:
    DistributionLayer(params={"reliability": True, "reliability_units": "count"}).check(regression)


def test_check_needs_no_locality_without_the_reliability_line(
    regression: ExplanationContext,
) -> None:
    DistributionLayer("gauss", params={"pdf": True}).check(regression)


def test_check_ignores_the_reliability_line_of_a_categorical_feature_edge_case(
    categorical_regression: ExplanationContext,
) -> None:
    DistributionLayer("gauss", params={"reliability": True}).check(categorical_regression)


def test_check_rejects_a_missing_locality_for_the_reliability_line(
    regression: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="'gauss' locality"):
        DistributionLayer("gauss", params={"reliability": True}).check(regression)


def test_check_rejects_count_units_without_a_kernel(regression: ExplanationContext) -> None:
    layer = DistributionLayer(
        "marginal", params={"reliability": True, "reliability_units": "count"}
    )

    with pytest.raises(ValueError, match="'count' needs the 'marginal' locality to be a kernel"):
        layer.check(regression)


def test_check_rejects_unknown_units(regression: ExplanationContext) -> None:
    with pytest.raises(ValueError, match="reliability_units"):
        DistributionLayer(params={"reliability_units": "percent"}).check(regression)
