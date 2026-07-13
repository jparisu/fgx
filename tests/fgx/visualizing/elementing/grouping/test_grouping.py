"""Unit tests for placeholder and collection elements."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Collection,
    Empty,
    Line,
    MatplotlibCanvas,
    PlotlyCanvas,
    Point,
    PointParameter,
)

RED = Color.from_name("red")


# ---------------------------------------------------------------------------
# Empty
# ---------------------------------------------------------------------------


def test_empty_matplotlib_draws_nothing(mpl_canvas: MatplotlibCanvas) -> None:
    Empty().render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 0
    assert len(mpl_canvas.ax().collections) == 0


def test_empty_plotly_draws_nothing(plotly_canvas: PlotlyCanvas) -> None:
    Empty().render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 0


def test_empty_ignores_params(mpl_canvas: MatplotlibCanvas) -> None:
    Empty().render_matplotlib(mpl_canvas, {"anything": 1})
    assert len(mpl_canvas.ax().lines) == 0


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def test_collection_renders_each_element(mpl_canvas: MatplotlibCanvas) -> None:
    Collection([Point(0, 0), Point(1, 1), Line([0, 1], [0, 1])]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 3


def test_collection_plotly_renders_each_element(plotly_canvas: PlotlyCanvas) -> None:
    Collection([Point(0, 0), Point(1, 1)]).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 2


def test_collection_forwards_call_site_params(plotly_canvas: PlotlyCanvas) -> None:
    Collection([Point(0, 0), Point(1, 1)]).render_plotly(plotly_canvas, {"color": RED})
    for trace in plotly_canvas.fig().data:
        assert trace.marker.color.startswith("rgba(")


def test_collection_with_empty_is_skipped(mpl_canvas: MatplotlibCanvas) -> None:
    Collection([Empty(), Point(0, 0, PointParameter(color=RED))]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1
