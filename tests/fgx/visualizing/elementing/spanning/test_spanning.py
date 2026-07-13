"""Unit tests for area and stacked-area elements."""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# Area
# ---------------------------------------------------------------------------


def test_area_matplotlib_adds_collection(mpl_canvas: MatplotlibCanvas) -> None:
    Area([0, 1, 2], [1, 2, 1], [0, 0, 0], AreaParameter(color=RED, alpha=0.3)).render_matplotlib(
        mpl_canvas
    )
    assert len(mpl_canvas.ax().collections) == 1


def test_area_plotly_uses_two_traces_with_fill(plotly_canvas: PlotlyCanvas) -> None:
    Area([0, 1, 2], [1, 2, 1], [0, 0, 0], AreaParameter(color=RED)).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    assert len(data) == 2
    assert data[1].fill == "tonexty"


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
    assert len(plotly_canvas.fig().data) == 2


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


def test_stacked_area_plotly_uses_stackgroup(plotly_canvas: PlotlyCanvas) -> None:
    StackedArea([0, 1, 2], [[1, 2, 1], [2, 1, 2]]).render_plotly(plotly_canvas)
    data = plotly_canvas.fig().data
    assert len(data) == 2
    assert all(trace.stackgroup == "one" for trace in data)


def test_stacked_area_series_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        StackedArea([0, 1, 2], [[1, 2, 1], [2, 1]])


def test_stacked_area_colors_length_mismatch_raises(mpl_canvas: MatplotlibCanvas) -> None:
    element = StackedArea([0, 1, 2], [[1, 2, 1], [2, 1, 2]], StackedAreaParameter(colors=[RED]))
    with pytest.raises(ValueError):
        element.render_matplotlib(mpl_canvas)
