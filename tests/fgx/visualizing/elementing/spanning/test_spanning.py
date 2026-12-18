"""Unit tests for area and stacked-area elements."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    Area,
    AreaBetweenCurve,
    AreaParameter,
    AreaUnderCurve,
    MatplotlibCanvas,
    PlotlyCanvas,
    StackedArea,
    StackedAreaParameter,
)

RED = Color.from_name("red")
BLUE = Color.from_name("blue")
NAN = float("nan")


# ---------------------------------------------------------------------------
# Area
# ---------------------------------------------------------------------------


def test_area_matplotlib_adds_collection(mpl_canvas: MatplotlibCanvas) -> None:
    Area([0, 1, 2], [1, 2, 1], [0, 0, 0], AreaParameter(color=RED, alpha=0.3)).render_matplotlib(
        mpl_canvas
    )
    assert len(mpl_canvas.ax().collections) == 1


def test_area_plotly_is_one_closed_polygon(plotly_canvas: PlotlyCanvas) -> None:
    Area([0, 1, 2], [1, 2, 1], [0, 0, 0], AreaParameter(color=RED)).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    assert len(data) == 1
    assert data[0].fill == "toself"
    # Along y1, back along y2, then closed on the first vertex.
    np.testing.assert_array_equal(data[0].x, [0, 1, 2, 2, 1, 0, 0])
    np.testing.assert_array_equal(data[0].y, [1, 2, 1, 0, 0, 0, 1])


def test_area_plotly_alpha_and_edge(plotly_canvas: PlotlyCanvas) -> None:
    params = AreaParameter(color=RED, alpha=0.5, edge_color=BLUE, edge_width=2.0)
    Area([0, 1], [1, 1], [0, 0], params).render_plotly(plotly_canvas)
    trace = plotly_canvas.fig().data[0]
    assert trace.fillcolor.endswith("0.502)")
    assert trace.line.width == 2.0


def test_area_nan_is_a_gap_on_both_backends(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    area = Area([0, 1, 2, 3, 4], [1, 2, NAN, 2, 1], [0, 0, 0, 0, 0])
    area.render_matplotlib(mpl_canvas)
    area.render_plotly(plotly_canvas)
    # matplotlib leaves the NaN column unfilled: two polygons.
    assert len(mpl_canvas.ax().collections[0].get_paths()) == 2
    xs = np.asarray(plotly_canvas.fig().data[0].x, dtype=float)
    assert int(np.isnan(xs).sum()) == 1
    assert 2.0 not in xs.tolist()


def test_area_all_nan_draws_nothing_on_plotly(plotly_canvas: PlotlyCanvas) -> None:
    Area([0, 1], [NAN, NAN], [0, 0]).render_plotly(plotly_canvas)
    assert len(plotly_canvas.fig().data) == 0


def test_area_default_params(mpl_canvas: MatplotlibCanvas) -> None:
    Area([0, 1], [1, 1], [0, 0]).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_area_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        Area([0, 1, 2], [1, 2], [0, 0, 0])


# ---------------------------------------------------------------------------
# AreaUnderCurve / AreaBetweenCurve
# ---------------------------------------------------------------------------


def test_area_under_curve_uses_baseline(mpl_canvas: MatplotlibCanvas) -> None:
    area = AreaUnderCurve([0, 1, 2], [1, 2, 1], baseline=0.5)
    assert list(area.y2) == [0.5, 0.5, 0.5]
    area.render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 1


def test_area_under_curve_default_baseline() -> None:
    area = AreaUnderCurve([0, 1], [1, 2])
    assert area.baseline == 0.0
    assert list(area.y2) == [0.0, 0.0]


def test_area_between_curve_equivalent_to_area(plotly_canvas: PlotlyCanvas) -> None:
    AreaBetweenCurve([0, 1, 2], [2, 3, 2], [1, 1, 1]).render_plotly(plotly_canvas)
    reference = plotly_canvas.fig().data[0]
    Area([0, 1, 2], [2, 3, 2], [1, 1, 1]).render_plotly(plotly_canvas)
    np.testing.assert_array_equal(reference.y, plotly_canvas.fig().data[1].y)


def test_area_under_curve_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        AreaUnderCurve([0, 1, 2], [1, 2])


# ---------------------------------------------------------------------------
# StackedArea
# ---------------------------------------------------------------------------


def test_stacked_area_matplotlib_one_band_per_series(mpl_canvas: MatplotlibCanvas) -> None:
    StackedArea(
        [0, 1, 2],
        [[1, 2, 1], [2, 1, 2]],
        StackedAreaParameter(colors=[RED, BLUE], alpha=0.5),
    ).render_matplotlib(mpl_canvas)
    assert len(mpl_canvas.ax().collections) == 2


def test_stacked_area_plotly_one_polygon_per_band(plotly_canvas: PlotlyCanvas) -> None:
    StackedArea([0, 1, 2], [[1, 2, 1], [2, 1, 2]]).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    assert len(data) == 2
    assert all(trace.fill == "toself" for trace in data)
    # The second band spans from the first band's top (1, 2, 1) to 3 everywhere.
    np.testing.assert_array_equal(data[1].y, [3, 3, 3, 1, 2, 1, 3])


def test_stacked_area_plotly_colors_and_alpha(plotly_canvas: PlotlyCanvas) -> None:
    StackedArea(
        [0, 1], [[1, 1], [1, 1]], StackedAreaParameter(colors=[RED, BLUE], alpha=0.5)
    ).render_plotly(plotly_canvas)
    fills = [trace.fillcolor for trace in plotly_canvas.fig().data]
    assert fills == ["rgba(255, 0, 0, 0.502)", "rgba(0, 0, 255, 0.502)"]


def test_stacked_area_nan_gap_propagates_up_the_stack(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    element = StackedArea([0, 1, 2, 3, 4], [[1, 1, NAN, 1, 1], [1, 1, 1, 1, 1]])
    element.render_matplotlib(mpl_canvas)
    element.render_plotly(plotly_canvas)
    # Both bands lose x = 2 (NaN is never read as zero) on both backends.
    assert [len(band.get_paths()) for band in mpl_canvas.ax().collections] == [2, 2]
    for trace in plotly_canvas.fig().data:
        xs = np.asarray(trace.x, dtype=float)
        assert int(np.isnan(xs).sum()) == 1 and 2.0 not in xs.tolist()


def test_stacked_area_labels_become_legend_groups(
    mpl_canvas: MatplotlibCanvas, plotly_canvas: PlotlyCanvas
) -> None:
    element = StackedArea([0, 1], [[1, 1], [1, 1]], labels=["a", "b"])
    element.render_plotly(plotly_canvas)
    element.render_matplotlib(mpl_canvas)
    data = plotly_canvas.fig().data
    assert [(trace.name, trace.legendgroup, trace.showlegend) for trace in data] == [
        ("a", "a", True),
        ("b", "b", True),
    ]
    assert [band.get_label() for band in mpl_canvas.ax().collections] == ["a", "b"]


def test_stacked_area_without_labels_hides_legend(plotly_canvas: PlotlyCanvas) -> None:
    StackedArea([0, 1], [[1, 1]]).render_plotly(plotly_canvas)
    assert plotly_canvas.fig().data[0].showlegend is False


def test_stacked_area_labels_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="labels"):
        StackedArea([0, 1], [[1, 1], [1, 1]], labels=["only one"])


def test_stacked_area_series_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        StackedArea([0, 1, 2], [[1, 2, 1], [2, 1]])


def test_stacked_area_colors_length_mismatch_raises(mpl_canvas: MatplotlibCanvas) -> None:
    element = StackedArea([0, 1, 2], [[1, 2, 1], [2, 1, 2]], StackedAreaParameter(colors=[RED]))
    with pytest.raises(ValueError):
        element.render_matplotlib(mpl_canvas)
