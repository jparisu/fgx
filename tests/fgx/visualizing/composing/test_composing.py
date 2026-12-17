"""Unit tests for the backend-agnostic figure/grid composition."""

from __future__ import annotations

from pathlib import Path

import pytest

from fgx.visualizing import (
    GridShape,
    LinePlot,
    MatplotlibFigureBuilder,
    PlotlyFigureBuilder,
    ScatterPlot,
)

# ---------------------------------------------------------------------------
# GridShape
# ---------------------------------------------------------------------------


def test_grid_shape_total_rows_with_distribution() -> None:
    assert GridShape(rows=3, cols=2, distribution_row=True).total_rows() == 4


def test_grid_shape_total_rows_without_distribution() -> None:
    assert GridShape(rows=2, cols=1).total_rows() == 2


def test_grid_shape_default_row_heights_shorter_distribution() -> None:
    heights = GridShape(rows=2, cols=1, distribution_row=True).resolved_row_heights()
    assert heights[-1] < heights[0]


def test_grid_shape_wrong_row_heights_length_raises() -> None:
    with pytest.raises(ValueError):
        GridShape(rows=2, cols=1, row_heights=[1.0]).resolved_row_heights()


def test_grid_shape_shared_y_and_labels() -> None:
    shape = GridShape(rows=2, cols=2, shared_y=True, col_labels=["a", "b"], row_labels=["r0", "r1"])
    assert shape.shared_y is True
    assert shape.col_labels == ["a", "b"]
    assert shape.row_labels == ["r0", "r1"]


def test_grid_shape_axis_font_size_defaults_to_none() -> None:
    assert GridShape(rows=1, cols=1).axis_font_size is None


def test_grid_shape_axis_font_size_is_stored() -> None:
    assert GridShape(rows=1, cols=1, axis_font_size=15.0).axis_font_size == 15.0


def test_matplotlib_builder_shared_y_and_labels_render() -> None:
    shape = GridShape(rows=2, cols=2, shared_y=True, col_labels=["x", "x"], row_labels=["p", "q"])
    panel = MatplotlibFigureBuilder().build(shape)
    for row in range(2):
        for col in range(2):
            LinePlot([0, 1, 2], [0, 1, 0]).render_matplotlib(panel.cell(row, col))
    # bottom-left cell carries both an x and a y axis label
    assert panel.cell(1, 0).ax().get_xlabel() == "x"
    assert panel.cell(0, 0).ax().get_ylabel() == "p"


# ---------------------------------------------------------------------------
# MatplotlibFigureBuilder
# ---------------------------------------------------------------------------


def test_matplotlib_builder_cells_and_distribution() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=2, cols=2, distribution_row=True))
    assert panel.cell(0, 0) is not None
    assert panel.cell(1, 1) is not None
    assert panel.distribution_cell(0) is not None


def test_matplotlib_builder_no_distribution_cell() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1))
    assert panel.distribution_cell(0) is None


def test_matplotlib_builder_axis_font_size_applies_to_labels_and_ticks() -> None:
    shape = GridShape(rows=1, cols=1, col_labels=["x"], row_labels=["y"], axis_font_size=17.0)
    panel = MatplotlibFigureBuilder().build(shape)
    LinePlot([0, 1, 2], [0, 1, 0]).render_matplotlib(panel.cell(0, 0))
    axes = panel.cell(0, 0).ax()
    assert axes.xaxis.label.get_fontsize() == 17.0
    assert axes.yaxis.label.get_fontsize() == 17.0
    assert all(tick.get_fontsize() == 17.0 for tick in axes.get_xticklabels())
    assert all(tick.get_fontsize() == 17.0 for tick in axes.get_yticklabels())


def test_matplotlib_builder_axis_font_size_covers_later_labels_and_ticks() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=2, axis_font_size=9.0))
    axes = panel.cell(0, 1).ax()
    axes.set_xlabel("late label")
    axes.set_xticks([0.0, 0.5, 1.0])
    axes.set_xticklabels(["a", "b", "c"])
    assert axes.xaxis.label.get_fontsize() == 9.0
    assert all(tick.get_fontsize() == 9.0 for tick in axes.get_xticklabels())


def test_matplotlib_builder_without_axis_font_size_keeps_default() -> None:
    import matplotlib as mpl

    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1, col_labels=["x"]))
    axes = panel.cell(0, 0).ax()
    default = mpl.font_manager.FontProperties(size=mpl.rcParams["axes.labelsize"]).get_size()
    assert axes.xaxis.label.get_fontsize() == default


def test_matplotlib_builder_render_and_save(tmp_path: Path) -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=2))
    for col in range(2):
        LinePlot([0, 1, 2], [0, 1, 0]).render_matplotlib(panel.cell(0, col))
    path = tmp_path / "grid.png"
    panel.save(str(path))
    assert path.exists() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# PlotlyFigureBuilder
# ---------------------------------------------------------------------------


def test_plotly_builder_merges_cell_traces_into_master() -> None:
    panel = PlotlyFigureBuilder().build(GridShape(rows=2, cols=1))
    LinePlot([0, 1, 2], [0, 1, 0]).render_plotly(panel.cell(0, 0))
    ScatterPlot([0, 1, 2], [1, 0, 1]).render_plotly(panel.cell(1, 0))
    figure = panel.canvas().fig()
    assert len(figure.data) == 2


def test_plotly_builder_distribution_row_traces() -> None:
    panel = PlotlyFigureBuilder().build(GridShape(rows=1, cols=2, distribution_row=True))
    for col in range(2):
        LinePlot([0, 1], [0, 1]).render_plotly(panel.cell(0, col))
        dist = panel.distribution_cell(col)
        assert dist is not None
        ScatterPlot([0, 1], [1, 0]).render_plotly(dist)
    assert len(panel.canvas().fig().data) == 4


def test_plotly_builder_axis_font_size_applies_to_every_axis() -> None:
    shape = GridShape(rows=1, cols=2, col_labels=["a", "b"], axis_font_size=16.0)
    panel = PlotlyFigureBuilder().build(shape)
    for col in range(2):
        LinePlot([0, 1, 2], [0, 1, 0]).render_plotly(panel.cell(0, col))
    layout = panel.canvas().fig().layout
    for axis in (layout.xaxis, layout.xaxis2, layout.yaxis, layout.yaxis2):
        assert axis.tickfont.size == 16.0
        assert axis.title.font.size == 16.0


def test_plotly_builder_without_axis_font_size_keeps_default() -> None:
    panel = PlotlyFigureBuilder().build(GridShape(rows=1, cols=1))
    LinePlot([0, 1, 2], [0, 1, 0]).render_plotly(panel.cell(0, 0))
    assert panel.canvas().fig().layout.xaxis.tickfont.size is None


def test_plotly_builder_save(tmp_path: Path) -> None:
    panel = PlotlyFigureBuilder().build(GridShape(rows=1, cols=1))
    LinePlot([0, 1, 2], [0, 1, 0]).render_plotly(panel.cell(0, 0))
    path = tmp_path / "grid.png"
    panel.save(str(path))
    assert path.exists() and path.stat().st_size > 0
