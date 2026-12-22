"""Unit tests for line and weighted-line elements."""

from __future__ import annotations

import time

import numpy as np
import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Line,
    LineBundle,
    LineParameter,
    MatplotlibPanel,
    PlotlyPanel,
    SegmentedLine,
    WeightedOpacityLine,
    WeightedOpacityLineParameter,
    WeightedWidthLine,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.lining._shared import MAX_PLOTLY_LEVELS

RED = Color.from_name("red")
NAN = float("nan")


def _trace_alpha(color: str) -> float:
    """Return the alpha channel of a plotly ``rgba(r, g, b, a)`` color string."""
    return float(color.rsplit(",", 1)[1].rstrip(")"))


def _xs(trace: object) -> list[float]:
    return [float(value) for value in trace.x]  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Line
# ---------------------------------------------------------------------------


def test_line_render_matplotlib(mpl_panel: MatplotlibPanel) -> None:
    Line([0, 1, 2], [0, 1, 0], LineParameter(color=RED, linewidth=2.0)).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().lines) == 1


def test_line_linestyle_mapped_to_plotly_dash(plotly_panel: PlotlyPanel) -> None:
    Line([0, 1], [0, 1], LineParameter(linestyle="--")).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].line.dash == "dash"


def test_line_default_params_render(plotly_panel: PlotlyPanel) -> None:
    Line([0, 1], [1, 0]).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].mode == "lines"


def test_line_nan_is_a_gap_on_both_backends(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    Line([0, 1, 2, 3], [0, NAN, 1, 2]).render_matplotlib(mpl_panel)
    Line([0, 1, 2, 3], [0, NAN, 1, 2]).render_plotly(plotly_panel)
    assert np.isnan(mpl_panel.ax().lines[0].get_ydata()[1])
    assert plotly_panel.fig().data[0].connectgaps in (None, False)


def test_line_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        Line([0, 1, 2], [0, 1])


# ---------------------------------------------------------------------------
# SegmentedLine
# ---------------------------------------------------------------------------


def test_segmented_line_keeps_all_points_with_gap(mpl_panel: MatplotlibPanel) -> None:
    SegmentedLine(
        [([0, 1, 2], [0, 1, 0]), ([3, 4, 5], [2, 3, 2])],
        LineParameter(color=RED),
    ).render_matplotlib(mpl_panel)
    xdata = np.asarray(mpl_panel.ax().lines[0].get_xdata(), dtype=float)
    # 3 + 3 points plus one NaN separator, and every original point is present.
    assert len(xdata) == 7
    assert bool(np.any(np.isnan(xdata)))
    assert {0.0, 1.0, 2.0, 3.0, 4.0, 5.0} <= set(xdata[~np.isnan(xdata)].tolist())


def test_segmented_line_plotly_breaks_gaps(plotly_panel: PlotlyPanel) -> None:
    SegmentedLine([([0, 1], [0, 1]), ([2, 3], [1, 0])]).render_plotly(plotly_panel)
    trace = plotly_panel.fig().data[0]
    assert trace.mode == "lines"
    assert trace.connectgaps is False


def test_segmented_line_nan_inside_segment_renders(plotly_panel: PlotlyPanel) -> None:
    SegmentedLine([([0, 1, 2], [0, NAN, 1])]).render_plotly(plotly_panel)
    assert plotly_panel.fig().data[0].connectgaps is False


def test_segmented_line_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        SegmentedLine([([0, 1, 2], [0, 1])])


# ---------------------------------------------------------------------------
# LineBundle
# ---------------------------------------------------------------------------


def test_line_bundle_is_one_matplotlib_collection(mpl_panel: MatplotlibPanel) -> None:
    LineBundle([([0, 1, 2], [0, 1, 0])] * 20, LineParameter(color=RED)).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1


def test_line_bundle_plotly_alpha_is_in_line_color(plotly_panel: PlotlyPanel) -> None:
    LineBundle([([0, 1], [0, 1])] * 3, LineParameter(color=RED, alpha=0.3)).render_plotly(
        plotly_panel
    )
    trace = plotly_panel.fig().data[0]
    # Alpha in the color (not the trace opacity) lets overlapping lines compound.
    assert _trace_alpha(trace.line.color) == pytest.approx(0.3, abs=0.01)
    assert trace.opacity is None


def test_line_bundle_nan_splits_polyline(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    bundle = LineBundle([([0, 1, 2, 3, 4], [0, 1, NAN, 1, 0])])
    bundle.render_matplotlib(mpl_panel)
    bundle.render_plotly(plotly_panel)
    assert len(mpl_panel.ax().collections[0].get_segments()) == 2
    np.testing.assert_array_equal(plotly_panel.fig().data[0].x, [0.0, 1.0, NAN, 3.0, 4.0])


def test_line_bundle_all_nan_draws_nothing(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    bundle = LineBundle([([0, 1], [NAN, NAN])])
    bundle.render_matplotlib(mpl_panel)
    bundle.render_plotly(plotly_panel)
    assert len(mpl_panel.ax().collections) == 0
    assert len(plotly_panel.fig().data) == 0


def test_line_bundle_widths_matplotlib_per_segment(mpl_panel: MatplotlibPanel) -> None:
    LineBundle(
        [([0, 1, 2], [0, 1, 0]), ([0, 1], [1, 0])], widths=[[1.0, 3.0], [2.0]]
    ).render_matplotlib(mpl_panel)
    collection = mpl_panel.ax().collections[0]
    assert len(mpl_panel.ax().collections) == 1
    assert np.asarray(collection.get_linewidths()).tolist() == [1.0, 3.0, 2.0]


def test_line_bundle_widths_plotly_one_trace_per_width(plotly_panel: PlotlyPanel) -> None:
    LineBundle(
        [([0, 1, 2], [0, 1, 0]), ([0, 1, 2], [1, 0, 1])],
        LineParameter(color=RED),
        widths=[[1.0, 1.0], [1.0, 2.0]],
    ).render_plotly(plotly_panel)
    data = plotly_panel.fig().data
    assert [trace.line.width for trace in data] == [1.0, 2.0]
    # The two width-1 segments of the first line are joined into one run.
    np.testing.assert_array_equal(data[0].x, [0.0, 1.0, 2.0, NAN, 0.0, 1.0])


def test_line_bundle_widths_many_curves_stay_bounded(plotly_panel: PlotlyPanel) -> None:
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 100)
    polylines = [(x, np.sin(6 * x) + offset) for offset in rng.normal(size=731)]
    widths = [rng.uniform(0.2, 2.7, 99) for _ in polylines]
    start = time.perf_counter()
    LineBundle(polylines, LineParameter(alpha=0.15), widths=widths).render_plotly(plotly_panel)
    elapsed = time.perf_counter() - start
    assert len(plotly_panel.fig().data) <= MAX_PLOTLY_LEVELS
    assert elapsed < 2.0


def test_line_bundle_nan_width_hides_segment(mpl_panel: MatplotlibPanel) -> None:
    LineBundle([([0, 1, 2], [0, 1, 0])], widths=[[NAN, 2.0]]).render_matplotlib(mpl_panel)
    assert np.asarray(mpl_panel.ax().collections[0].get_linewidths()).tolist() == [2.0]


def test_line_bundle_drops_degenerate_polylines(mpl_panel: MatplotlibPanel) -> None:
    LineBundle([([0.0], [0.0])], widths=[[]]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 0


def test_line_bundle_widths_count_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="one sequence per polyline"):
        LineBundle([([0, 1, 2], [0, 1, 0])], widths=[[1.0, 1.0], [1.0]])


def test_line_bundle_widths_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match=r"len\(x\) - 1"):
        LineBundle([([0, 1, 2], [0, 1, 0])], widths=[[1.0, 1.0, 1.0]])


# ---------------------------------------------------------------------------
# WeightedWidthLine
# ---------------------------------------------------------------------------


def test_weighted_width_line_matplotlib_adds_collection(mpl_panel: MatplotlibPanel) -> None:
    WeightedWidthLine([0, 1, 2], [0, 1, 0], [1.0, 4.0]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1
    assert np.asarray(mpl_panel.ax().collections[0].get_linewidths()).tolist() == [1.0, 4.0]


def test_weighted_width_line_plotly_one_trace_per_distinct_width(
    plotly_panel: PlotlyPanel,
) -> None:
    WeightedWidthLine(
        [0, 1, 2, 3], [0, 1, 0, 1], [1.0, 4.0, 1.0], WeightedWidthLineParameter(color=RED)
    ).render_plotly(plotly_panel)
    data = plotly_panel.fig().data
    assert [trace.line.width for trace in data] == [1.0, 4.0]
    np.testing.assert_array_equal(data[0].x, [0.0, 1.0, NAN, 2.0, 3.0])


def test_weighted_width_line_plotly_long_line_is_bucketed(plotly_panel: PlotlyPanel) -> None:
    x = np.arange(100.0)
    widths = np.linspace(0.4, 2.9, 99)
    WeightedWidthLine(x, np.sin(x), widths).render_plotly(plotly_panel)  # type: ignore[arg-type]
    data = plotly_panel.fig().data
    assert len(data) == MAX_PLOTLY_LEVELS
    assert data[0].line.width == pytest.approx(widths[:7].mean())
    assert len({trace.line.color for trace in data}) == 1


def test_weighted_width_line_plotly_alpha_in_color(plotly_panel: PlotlyPanel) -> None:
    WeightedWidthLine(
        [0, 1, 2], [0, 1, 0], [1.0, 2.0], WeightedWidthLineParameter(color=RED, alpha=0.4)
    ).render_plotly(plotly_panel)
    assert all(
        _trace_alpha(trace.line.color) == pytest.approx(0.4, abs=0.01)
        for trace in plotly_panel.fig().data
    )


def test_weighted_width_line_default_color_matches_matplotlib(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    WeightedWidthLine([0, 1], [0, 1], [2.0]).render_matplotlib(mpl_panel)
    WeightedWidthLine([0, 1], [0, 1], [2.0]).render_plotly(plotly_panel)
    r, g, b, _ = mpl_panel.ax().collections[0].get_colors()[0]
    expected = f"rgba({round(r * 255)}, {round(g * 255)}, {round(b * 255)}, 1.000)"
    assert plotly_panel.fig().data[0].line.color == expected


def test_weighted_width_line_nan_is_a_gap(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    line = WeightedWidthLine([0, 1, 2, 3, 4], [0, 1, NAN, 1, 0], [1.0, 2.0, 3.0, NAN])
    line.render_matplotlib(mpl_panel)
    line.render_plotly(plotly_panel)
    assert np.asarray(mpl_panel.ax().collections[0].get_linewidths()).tolist() == [1.0]
    assert [_xs(trace) for trace in plotly_panel.fig().data] == [[0.0, 1.0]]


def test_weighted_width_line_single_segment(mpl_panel: MatplotlibPanel) -> None:
    WeightedWidthLine([0, 1], [0, 1], [2.0]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1


def test_weighted_width_line_no_segment_draws_nothing(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    WeightedWidthLine([0], [0], []).render_matplotlib(mpl_panel)
    WeightedWidthLine([0], [0], []).render_plotly(plotly_panel)
    assert len(mpl_panel.ax().collections) == 0
    assert len(plotly_panel.fig().data) == 0


def test_weighted_width_line_wrong_widths_length_raises() -> None:
    with pytest.raises(ValueError, match="per segment"):
        WeightedWidthLine([0, 1, 2], [0, 1, 0], [1.0, 2.0, 3.0, 4.0])


def test_weighted_width_line_per_point_widths_become_segment_means() -> None:
    line = WeightedWidthLine([0, 1, 2], [0, 1, 0], [1.0, 3.0, 5.0])
    assert list(line.widths) == [2.0, 4.0]


def test_weighted_width_line_per_point_widths_draw_one_collection(
    mpl_panel: MatplotlibPanel,
) -> None:
    WeightedWidthLine([0, 1, 2, 3], [0, 1, 0, 1], [1.0, 2.0, 3.0, 4.0]).render_matplotlib(mpl_panel)
    widths = mpl_panel.ax().collections[0].get_linewidths()
    assert list(widths) == [1.5, 2.5, 3.5]


def test_weighted_width_line_mismatched_xy_raises() -> None:
    with pytest.raises(ValueError):
        WeightedWidthLine([0, 1, 2], [0, 1], [1.0, 2.0])


# ---------------------------------------------------------------------------
# WeightedOpacityLine
# ---------------------------------------------------------------------------


def test_weighted_opacity_line_matplotlib(mpl_panel: MatplotlibPanel) -> None:
    WeightedOpacityLine([0, 1, 2], [0, 1, 0], [0.2, 0.9]).render_matplotlib(mpl_panel)
    colors = mpl_panel.ax().collections[0].get_colors()
    assert len(mpl_panel.ax().collections) == 1
    assert colors[:, 3].tolist() == pytest.approx([0.2, 0.9])


def test_weighted_opacity_line_plotly_opacity_per_level(plotly_panel: PlotlyPanel) -> None:
    WeightedOpacityLine(
        [0, 1, 2], [0, 1, 0], [0.2, 0.9], WeightedOpacityLineParameter(color=RED)
    ).render_plotly(plotly_panel)
    data = plotly_panel.fig().data
    alphas = [_trace_alpha(trace.line.color) for trace in data]
    assert alphas == [pytest.approx(0.2, abs=0.01), pytest.approx(0.9, abs=0.01)]


def test_weighted_opacity_line_plotly_long_line_is_bucketed(plotly_panel: PlotlyPanel) -> None:
    x = np.arange(200.0)
    WeightedOpacityLine(x, np.cos(x), np.linspace(0.0, 1.0, 199)).render_plotly(  # type: ignore[arg-type]
        plotly_panel
    )
    assert len(plotly_panel.fig().data) == MAX_PLOTLY_LEVELS


def test_weighted_opacity_line_nan_weight_is_a_gap(
    mpl_panel: MatplotlibPanel, plotly_panel: PlotlyPanel
) -> None:
    line = WeightedOpacityLine([0, 1, 2, 3], [0, 1, 0, 1], [0.5, NAN, 0.5])
    line.render_matplotlib(mpl_panel)
    line.render_plotly(plotly_panel)
    assert len(mpl_panel.ax().collections[0].get_segments()) == 2
    np.testing.assert_array_equal(plotly_panel.fig().data[0].x, [0.0, 1.0, NAN, 2.0, 3.0])


def test_weighted_opacity_line_default_color(mpl_panel: MatplotlibPanel) -> None:
    WeightedOpacityLine([0, 1], [0, 1], [0.5]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 1


def test_weighted_opacity_line_wrong_weights_length_raises() -> None:
    with pytest.raises(ValueError):
        WeightedOpacityLine([0, 1, 2], [0, 1, 0], [0.5])


def test_weighted_opacity_line_per_point_weights_become_segment_means() -> None:
    line = WeightedOpacityLine([0, 1, 2], [0, 1, 0], [0.0, 0.5, 1.0])
    assert list(line.weights) == [0.25, 0.75]


def test_weighted_opacity_line_single_point_with_one_weight_edge_case(
    mpl_panel: MatplotlibPanel,
) -> None:
    WeightedOpacityLine([0], [0], [0.5]).render_matplotlib(mpl_panel)
    assert len(mpl_panel.ax().collections) == 0
