"""Unit tests for placeholder and collection elements."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Collection,
    Empty,
    Line,
    MatplotlibPanel,
    PlotlyPanel,
    Point,
    PointParameter,
)

RED = Color.from_name("red")


# ---------------------------------------------------------------------------
# Empty
# ---------------------------------------------------------------------------


def test_empty_matplotlib_draws_nothing(mpl_panel: MatplotlibPanel) -> None:
    Empty().render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().lines) == 0
    assert len(mpl_panel.ax().collections) == 0


def test_empty_plotly_draws_nothing(plotly_panel: PlotlyPanel) -> None:
    Empty().render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data) == 0


def test_empty_ignores_params(mpl_panel: MatplotlibPanel) -> None:
    Empty().render_matplotlib(mpl_panel, {"anything": 1})
    assert len(mpl_panel.ax().lines) == 0


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def test_collection_renders_each_element(mpl_panel: MatplotlibPanel) -> None:
    Collection([Point(0, 0), Point(1, 1), Line([0, 1], [0, 1])]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().lines) == 3


def test_collection_plotly_renders_each_element(plotly_panel: PlotlyPanel) -> None:
    Collection([Point(0, 0), Point(1, 1)]).render_plotly(plotly_panel)
    assert len(plotly_panel.fig().data) == 2


def test_collection_forwards_call_site_params(plotly_panel: PlotlyPanel) -> None:
    Collection([Point(0, 0), Point(1, 1)]).render_plotly(plotly_panel, {"color": RED})
    for trace in plotly_panel.fig().data:
        assert trace.marker.color.startswith("rgba(")


def test_collection_with_empty_is_skipped(mpl_panel: MatplotlibPanel) -> None:
    Collection([Empty(), Point(0, 0, PointParameter(color=RED))]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().lines) == 1
