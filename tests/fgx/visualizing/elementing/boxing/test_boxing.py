"""Unit tests for box-plot and violin-plot elements."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    BoxPlot,
    BoxPlotParameter,
    MatplotlibCanvas,
    PlotlyCanvas,
    ViolinPlot,
    ViolinPlotParameter,
)

RED = Color.from_name("red")
BLUE = Color.from_name("blue")


# ---------------------------------------------------------------------------
# BoxPlot
# ---------------------------------------------------------------------------


def test_boxplot_matplotlib_renders(mpl_canvas: MatplotlibCanvas) -> None:
    BoxPlot([1, 2, 3, 4, 5], "A", BoxPlotParameter(color=RED)).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().patches) == 1  # patch_artist box


def test_boxplot_label_sets_tick(mpl_canvas: MatplotlibCanvas) -> None:
    BoxPlot([1, 2, 3], "MyBox").render_matplotlib(mpl_canvas)
    labels = [t.get_text() for t in mpl_canvas.ax().get_xticklabels()]
    assert "MyBox" in labels


def test_boxplot_plotly_named_trace(plotly_canvas: PlotlyCanvas) -> None:
    BoxPlot([1, 2, 3], "A", BoxPlotParameter(color=RED, show_outliers=True)).render_plotly(
        plotly_canvas
    )
    trace = plotly_canvas.fig().data[0]
    assert trace.type == "box"
    assert trace.name == "A"
    assert trace.boxpoints == "outliers"


def test_boxplot_no_params_renders(mpl_canvas: MatplotlibCanvas) -> None:
    BoxPlot([1, 2, 3, 4]).render_matplotlib(mpl_canvas)
    # no patch_artist requested -> no filled patch, but still renders lines
    assert len(mpl_canvas.ax().lines) > 0


# ---------------------------------------------------------------------------
# ViolinPlot
# ---------------------------------------------------------------------------


def test_violinplot_matplotlib_renders(mpl_canvas: MatplotlibCanvas) -> None:
    ViolinPlot([1, 2, 3, 4, 5], "V", ViolinPlotParameter(color=BLUE)).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) >= 1


def test_violinplot_show_box_adds_boxplot(mpl_canvas: MatplotlibCanvas) -> None:
    ViolinPlot(
        [1, 2, 3, 4, 5], "V", ViolinPlotParameter(color=BLUE, show_box=True)
    ).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) > 0  # box overlay lines


def test_violinplot_plotly_named_trace(plotly_canvas: PlotlyCanvas) -> None:
    ViolinPlot([1, 2, 3], "V", ViolinPlotParameter(show_box=True)).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    assert trace.type == "violin"
    assert trace.name == "V"
    assert trace.box.visible is True


def test_violinplot_no_params_renders(mpl_canvas: MatplotlibCanvas) -> None:
    ViolinPlot([1, 2, 3, 4]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) >= 1


def test_violin_plotly_ends_at_data_extrema(plotly_canvas: PlotlyCanvas) -> None:
    # Like matplotlib's violinplot, the violin does not extend past the data.
    ViolinPlot([0.1, 0.5, 0.9]).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].spanmode == "hard"
