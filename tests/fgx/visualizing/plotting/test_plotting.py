"""Unit tests for the derived math->visual plotters."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.dataholding import Grid, HyperPlane
from fgx.mathing.distributing.parametrizing import GaussianDistribution
from fgx.visualizing import (
    BandPlot,
    Color,
    DistributionPlot,
    GroupedDistributionPlot,
    LinePlot,
    MatplotlibCanvas,
    MultiLinePlot,
    PlotlyCanvas,
    RugPlot,
    ScatterPlot,
    WeightedLinePlot,
)

_GROUPS = ["a", "b", "c"]
_SERIES = ["x", "y"]
_GROUP_DATA = [
    [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]],
    [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]],
    [[0.3, 0.4, 0.5], [0.4, 0.5, 0.6]],
]

X = [0.0, 1.0, 2.0, 3.0]
Y = [0.0, 1.0, 0.0, 1.0]


# ---------------------------------------------------------------------------
# LinePlot
# ---------------------------------------------------------------------------


def test_line_plot_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    LinePlot(X, Y).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1


def test_line_plot_plotly(plotly_canvas: PlotlyCanvas) -> None:
    LinePlot(X, Y).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].mode == "lines"


def test_line_plot_from_hyperplane(mpl_canvas: MatplotlibCanvas) -> None:
    grid = Grid({"x": np.array(X)})
    LinePlot.from_hyperplane(HyperPlane(grid, np.array(Y))).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1


def test_line_plot_from_hyperplane_requires_1d() -> None:
    grid = Grid({"a": np.array([0.0, 1.0]), "b": np.array([0.0, 1.0])})
    with pytest.raises(ValueError):
        LinePlot.from_hyperplane(HyperPlane(grid, np.zeros((2, 2))))


# ---------------------------------------------------------------------------
# MultiLinePlot
# ---------------------------------------------------------------------------


def test_multi_line_plot_one_line_per_series(mpl_canvas: MatplotlibCanvas) -> None:
    MultiLinePlot([[0, 1, 2], [2, 1, 0], [1, 1, 1]]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 3


def test_multi_line_plot_custom_colors_plotly(plotly_canvas: PlotlyCanvas) -> None:
    MultiLinePlot(
        [[0, 1], [1, 0]], x=[0, 1], colors=[Color.from_name("red"), Color.from_name("blue")]
    ).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 2


def test_multi_line_plot_empty_raises() -> None:
    with pytest.raises(ValueError):
        MultiLinePlot([])


def test_multi_line_plot_ragged_raises() -> None:
    with pytest.raises(ValueError):
        MultiLinePlot([[0, 1, 2], [0, 1]])


# ---------------------------------------------------------------------------
# WeightedLinePlot
# ---------------------------------------------------------------------------


def test_weighted_line_opacity_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedLinePlot(X, Y, [0.1, 0.5, 0.9, 1.0], mode="opacity").render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_line_width_per_segment(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedLinePlot(X, Y, [1.0, 2.0, 3.0], mode="width").render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_line_unknown_mode_raises() -> None:
    with pytest.raises(ValueError):
        WeightedLinePlot(X, Y, [0.1, 0.5, 0.9, 1.0], mode="bogus")


def test_weighted_line_bad_weight_length_raises() -> None:
    with pytest.raises(ValueError):
        WeightedLinePlot(X, Y, [0.1, 0.5])


# ---------------------------------------------------------------------------
# BandPlot
# ---------------------------------------------------------------------------


def test_band_plot_area_and_center(mpl_canvas: MatplotlibCanvas) -> None:
    BandPlot(X, [0, 0, 0, 0], [1, 2, 1, 2], center=Y).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1  # the area band
    assert len(mpl_canvas.ax().lines) == 1  # the center curve


def test_band_plot_no_center_plotly(plotly_canvas: PlotlyCanvas) -> None:
    BandPlot(X, [0, 0, 0, 0], [1, 2, 1, 2]).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 2  # area uses two traces


# ---------------------------------------------------------------------------
# DistributionPlot
# ---------------------------------------------------------------------------


def test_distribution_histogram(mpl_canvas: MatplotlibCanvas) -> None:
    DistributionPlot([1, 2, 2, 3, 3, 3], kind="histogram", bins=3).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().patches) == 3


def test_distribution_density_from_distribution_plotly(plotly_canvas: PlotlyCanvas) -> None:
    dist = GaussianDistribution(mean=0.0, variance=1.0)
    DistributionPlot.from_distribution(dist, kind="density").render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) >= 1


def test_distribution_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        DistributionPlot([1, 2, 3], kind="bogus")


def test_distribution_sampled_kind_requires_rng() -> None:
    dist = GaussianDistribution(mean=0.0, variance=1.0)
    with pytest.raises(ValueError):
        DistributionPlot.from_distribution(dist, kind="histogram")


# ---------------------------------------------------------------------------
# RugPlot / ScatterPlot
# ---------------------------------------------------------------------------


def test_rug_plot_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    RugPlot([0.1, 0.5, 1.2, 2.9]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_rug_plot_plotly(plotly_canvas: PlotlyCanvas) -> None:
    RugPlot([0.1, 0.5, 1.2]).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].mode == "markers"


def test_scatter_plot_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    ScatterPlot(X, Y).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_scatter_plot_from_hyperplanes(mpl_canvas: MatplotlibCanvas) -> None:
    grid = Grid({"i": np.array([0.0, 1.0, 2.0, 3.0])})
    xhp = HyperPlane(grid, np.array(X))
    yhp = HyperPlane(grid, np.array(Y))
    ScatterPlot.from_hyperplanes(xhp, yhp).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


# ---------------------------------------------------------------------------
# GroupedDistributionPlot
# ---------------------------------------------------------------------------


def test_grouped_violin_matplotlib_sets_group_ticks(mpl_canvas: MatplotlibCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_matplotlib(
        mpl_canvas
    )
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert labels == _GROUPS
    assert len(mpl_canvas.ax().collections) > 0


def test_grouped_box_matplotlib_renders(mpl_canvas: MatplotlibCanvas) -> None:
    GroupedDistributionPlot(
        _GROUPS,
        _SERIES,
        _GROUP_DATA,
        kind="box",
        colors=[Color.from_name("red"), Color.from_name("blue")],
    ).render_matplotlib(mpl_canvas)
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert labels == _GROUPS


def test_grouped_violin_plotly_one_trace_per_series(plotly_canvas: PlotlyCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="violin").render_plotly(
        plotly_canvas
    )
    assert len(plotly_canvas.fig().data) == len(_SERIES)
    assert plotly_canvas.fig().layout.violinmode == "group"


def test_grouped_box_plotly_group_mode(plotly_canvas: PlotlyCanvas) -> None:
    GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="box").render_plotly(plotly_canvas)
    assert plotly_canvas.fig().layout.boxmode == "group"


def test_grouped_skips_empty_cell(mpl_canvas: MatplotlibCanvas) -> None:
    data = [[[], [0.5, 0.6]], [[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.3], [0.4, 0.5]]]
    GroupedDistributionPlot(_GROUPS, _SERIES, data, kind="violin").render_matplotlib(mpl_canvas)
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert labels == _GROUPS


def test_grouped_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA, kind="swarm")


def test_grouped_wrong_shape_raises() -> None:
    with pytest.raises(ValueError):
        GroupedDistributionPlot(_GROUPS, _SERIES, _GROUP_DATA[:1], kind="violin")
