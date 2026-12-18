"""Unit tests for point, scatter, and error-bar elements."""

from __future__ import annotations

import math

import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    ErrorBar,
    ErrorBarParameter,
    MatplotlibCanvas,
    PlotlyCanvas,
    Point,
    PointParameter,
    Scatter,
    ScatterParameter,
)

RED = Color.from_name("red")
BLUE = Color.from_name("blue")


# ---------------------------------------------------------------------------
# Point
# ---------------------------------------------------------------------------


def test_point_render_matplotlib_adds_line(mpl_canvas: MatplotlibCanvas) -> None:
    Point(1.0, 2.0, PointParameter(color=RED, marker="o", size=5.0)).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1


def test_point_render_plotly_adds_marker_trace(plotly_canvas: PlotlyCanvas) -> None:
    Point(1.0, 2.0, PointParameter(color=RED, size=5.0)).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    assert trace.mode == "markers"
    assert trace.marker.color.startswith("rgba(")


def test_point_render_with_call_site_params(plotly_canvas: PlotlyCanvas) -> None:
    Point(0.0, 0.0).render_plotly(plotly_canvas, {"color": BLUE})
    assert plotly_canvas.fig().data[0].marker.color.startswith("rgba(")


def test_point_no_params_renders_without_error(mpl_canvas: MatplotlibCanvas) -> None:
    Point(0.0, 0.0).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().lines) == 1


# ---------------------------------------------------------------------------
# Scatter
# ---------------------------------------------------------------------------


def test_scatter_render_matplotlib_adds_collection(mpl_canvas: MatplotlibCanvas) -> None:
    Scatter([1, 2, 3], [3, 2, 1]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_scatter_per_point_colors_plotly(plotly_canvas: PlotlyCanvas) -> None:
    params = ScatterParameter(colors=[RED, BLUE], sizes=[25.0, 100.0])
    Scatter([1, 2], [2, 1], params).render_plotly(plotly_canvas)
    marker = plotly_canvas.fig().data[0].marker
    assert len(marker.color) == 2
    # Matplotlib areas (points^2) become plotly diameters (pixels at 100 dpi).
    assert tuple(marker.size) == pytest.approx((5.0 * 100 / 72, 10.0 * 100 / 72))


def test_scatter_parameter_plotly_size_is_area_converted() -> None:
    marker = ScatterParameter(size=36.0).to_plotly()["marker"]
    assert marker["size"] == pytest.approx(6.0 * 100 / 72)


def test_scatter_parameter_plotly_line_symbol_gets_visible_outline() -> None:
    marker = ScatterParameter(color=RED, marker="|", size=20.0).to_plotly()["marker"]
    assert marker["symbol"] == "line-ns"
    assert marker["line"] == {"width": pytest.approx(100 / 72), "color": marker["color"]}


def test_scatter_parameter_plotly_filled_symbol_has_no_outline() -> None:
    marker = ScatterParameter(marker="o", size=4.0).to_plotly()["marker"]
    assert "line" not in marker and marker["size"] == pytest.approx(2.0 * 100 / 72)


def test_scatter_parameter_plotly_zero_size_edge_case() -> None:
    assert ScatterParameter(size=0.0).to_plotly()["marker"]["size"] == 0.0


def test_scatter_parameter_plotly_negative_size_is_clamped() -> None:
    assert math.isclose(ScatterParameter(sizes=[-4.0]).to_plotly()["marker"]["size"][0], 0.0)


def test_point_parameter_plotly_line_symbol_outline() -> None:
    marker = PointParameter(marker="_").to_plotly()["marker"]
    assert marker["symbol"] == "line-ew" and "color" not in marker["line"]


def test_scatter_mismatched_xy_raises() -> None:
    with pytest.raises(ValueError):
        Scatter([1, 2], [1])


def test_scatter_sizes_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        Scatter([1, 2, 3], [1, 2, 3], ScatterParameter(sizes=[1.0, 2.0]))


def test_scatter_colors_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        Scatter([1, 2], [1, 2], ScatterParameter(colors=[RED]))


# ---------------------------------------------------------------------------
# ErrorBar
# ---------------------------------------------------------------------------


def test_errorbar_render_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    ErrorBar(
        [1, 2],
        [2, 1],
        xerr=[0.1, 0.2],
        yerr=0.3,
        params=ErrorBarParameter(color=RED, linewidth=2.0, capsize=4.0),
    ).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().containers) == 1


def test_errorbar_render_plotly_array_and_scalar(plotly_canvas: PlotlyCanvas) -> None:
    ErrorBar([1, 2], [2, 1], xerr=[0.1, 0.2], yerr=0.3).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    assert tuple(trace.error_x.array) == (0.1, 0.2)
    assert trace.error_y.value == 0.3


def test_errorbar_no_errors_still_renders(plotly_canvas: PlotlyCanvas) -> None:
    ErrorBar([1, 2], [2, 1]).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 1


def test_errorbar_xerr_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        ErrorBar([1, 2, 3], [1, 2, 3], xerr=[0.1, 0.2])
