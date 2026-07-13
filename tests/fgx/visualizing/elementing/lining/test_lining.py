"""Unit tests for line and weighted-line elements."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Line,
    LineParameter,
    MatplotlibCanvas,
    PlotlyCanvas,
    SegmentedLine,
    WeightedOpacityLine,
    WeightedOpacityLineParameter,
    WeightedWidthLine,
    WeightedWidthLineParameter,
)

RED = Color.from_name("red")


# ---------------------------------------------------------------------------
# Line
# ---------------------------------------------------------------------------


def test_line_render_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    Line([0, 1, 2], [0, 1, 0], LineParameter(color=RED, linewidth=2.0)).render_matplotlib(
        mpl_canvas
    )
    assert len(mpl_canvas.ax().lines) == 1


def test_line_linestyle_mapped_to_plotly_dash(plotly_canvas: PlotlyCanvas) -> None:
    Line([0, 1], [0, 1], LineParameter(linestyle="--")).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].line.dash == "dash"


def test_line_default_params_render(plotly_canvas: PlotlyCanvas) -> None:
    Line([0, 1], [1, 0]).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].mode == "lines"


def test_line_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        Line([0, 1, 2], [0, 1])


# ---------------------------------------------------------------------------
# SegmentedLine
# ---------------------------------------------------------------------------


def test_segmented_line_keeps_all_points_with_gap(mpl_canvas: MatplotlibCanvas) -> None:
    SegmentedLine(
        [([0, 1, 2], [0, 1, 0]), ([3, 4, 5], [2, 3, 2])],
        LineParameter(color=RED),
    ).render_matplotlib(mpl_canvas)
    xdata = np.asarray(mpl_canvas.ax().lines[0].get_xdata(), dtype=float)
    # 3 + 3 points plus one NaN separator, and every original point is present.
    assert len(xdata) == 7
    assert bool(np.any(np.isnan(xdata)))
    assert {0.0, 1.0, 2.0, 3.0, 4.0, 5.0} <= set(xdata[~np.isnan(xdata)].tolist())


def test_segmented_line_plotly_breaks_gaps(plotly_canvas: PlotlyCanvas) -> None:
    SegmentedLine([([0, 1], [0, 1]), ([2, 3], [1, 0])]).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    assert trace.mode == "lines"
    assert trace.connectgaps is False


def test_segmented_line_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        SegmentedLine([([0, 1, 2], [0, 1])])


# ---------------------------------------------------------------------------
# WeightedWidthLine
# ---------------------------------------------------------------------------


def test_weighted_width_line_matplotlib_adds_collection(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedWidthLine([0, 1, 2], [0, 1, 0], [1.0, 4.0]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_width_line_plotly_one_trace_per_segment(plotly_canvas: PlotlyCanvas) -> None:
    WeightedWidthLine(
        [0, 1, 2], [0, 1, 0], [1.0, 4.0], WeightedWidthLineParameter(color=RED)
    ).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 2


def test_weighted_width_line_single_segment(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedWidthLine([0, 1], [0, 1], [2.0]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_width_line_wrong_widths_length_raises() -> None:
    with pytest.raises(ValueError):
        WeightedWidthLine([0, 1, 2], [0, 1, 0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# WeightedOpacityLine
# ---------------------------------------------------------------------------


def test_weighted_opacity_line_matplotlib(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedOpacityLine([0, 1, 2], [0, 1, 0], [0.2, 0.9]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_opacity_line_plotly_opacity_per_segment(plotly_canvas: PlotlyCanvas) -> None:
    WeightedOpacityLine(
        [0, 1, 2], [0, 1, 0], [0.2, 0.9], WeightedOpacityLineParameter(color=RED)
    ).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    assert (data[0].opacity, data[1].opacity) == (pytest.approx(0.2), pytest.approx(0.9))


def test_weighted_opacity_line_default_color(mpl_canvas: MatplotlibCanvas) -> None:
    WeightedOpacityLine([0, 1], [0, 1], [0.5]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_weighted_opacity_line_wrong_weights_length_raises() -> None:
    with pytest.raises(ValueError):
        WeightedOpacityLine([0, 1, 2], [0, 1, 0], [0.5])
