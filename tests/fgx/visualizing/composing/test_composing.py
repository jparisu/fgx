"""Unit tests for the backend-agnostic figure/grid composition."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import pytest

from fgx.visualizing import (
    Color,
    GridShape,
    GroupedDistribution,
    Line,
    MatplotlibFigureBuilder,
    MatplotlibPanel,
    MatplotlibPanelGrid,
    PanelGrid,
    PlotlyFigureBuilder,
    PlotlyPanel,
    Scatter,
    StackedHistogram,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_GROUP_DATA = [[[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]], [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]]


def _plotly_panel(shape: GridShape) -> PanelGrid:
    pytest.importorskip("plotly")
    return PlotlyFigureBuilder().build(shape)


def _cell(panel: PanelGrid, row: int, col: int) -> PlotlyPanel:
    panel = panel.cell(row, col)
    assert isinstance(panel, PlotlyPanel)
    return panel


def _distribution(panel: PanelGrid, col: int) -> PlotlyPanel:
    panel = panel.distribution_cell(col)
    assert isinstance(panel, PlotlyPanel)
    return panel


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
            Line([0, 1, 2], [0, 1, 0]).render_matplotlib(panel.cell(row, col))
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
    Line([0, 1, 2], [0, 1, 0]).render_matplotlib(panel.cell(0, 0))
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
        Line([0, 1, 2], [0, 1, 0]).render_matplotlib(panel.cell(0, col))
    path = tmp_path / "grid.png"
    panel.save(str(path))
    assert path.exists() and path.stat().st_size > 0


def test_matplotlib_builder_hides_inner_tick_labels() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=2, cols=2))
    inner = panel.cell(0, 1)
    assert isinstance(inner, MatplotlibPanel)
    assert not inner.ax().xaxis.get_tick_params()["labelbottom"]
    assert not inner.ax().yaxis.get_tick_params()["labelleft"]
    plt.close(inner.figure())


# ---------------------------------------------------------------------------
# PanelGrid
# ---------------------------------------------------------------------------


def test_panel_grid_to_bytes_png() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1))
    Line([0, 1], [0, 1]).render_matplotlib(panel.cell(0, 0))
    assert panel.to_bytes().startswith(PNG_MAGIC)
    plt.close("all")


def test_panel_grid_to_bytes_forwards_format_and_options() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1))
    assert b"<svg" in panel.to_bytes("svg", transparent=True)
    plt.close("all")


def test_panel_grid_save_accepts_path(tmp_path: Path) -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1))
    path = tmp_path / "grid.pdf"
    panel.save(path)
    assert path.read_bytes().startswith(b"%PDF")
    plt.close("all")


def test_panel_grid_to_bytes_finalizes_once() -> None:
    calls: list[int] = []
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1))
    reference = panel.cell(0, 0)
    grid = MatplotlibPanelGrid({(0, 0): reference}, {}, lambda: reference, lambda: calls.append(1))
    grid.to_bytes("png")
    grid.to_bytes("png")
    assert calls == [1]
    plt.close("all")


def test_panel_grid_to_bytes_unknown_format_raises() -> None:
    panel = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=1))
    with pytest.raises(ValueError):
        panel.to_bytes("html")
    plt.close("all")


# ---------------------------------------------------------------------------
# PlotlyFigureBuilder
# ---------------------------------------------------------------------------


def test_plotly_builder_merges_cell_traces_into_master() -> None:
    panel = _plotly_panel(GridShape(rows=2, cols=1))
    Line([0, 1, 2], [0, 1, 0]).render_plotly(_cell(panel, 0, 0))
    Scatter([0, 1, 2], [1, 0, 1]).render_plotly(_cell(panel, 1, 0))
    figure = panel.figure_panel().fig()
    assert len(figure.data) == 2
    assert (figure.data[0].xaxis, figure.data[1].xaxis) == ("x", "x2")


def test_plotly_builder_distribution_row_traces() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2, distribution_row=True))
    for col in range(2):
        Line([0, 1], [0, 1]).render_plotly(_cell(panel, 0, col))
        Scatter([0, 1], [1, 0]).render_plotly(_distribution(panel, col))
    assert len(panel.figure_panel().fig().data) == 4


def test_plotly_builder_axis_font_size_applies_to_every_axis() -> None:
    shape = GridShape(rows=1, cols=2, col_labels=["a", "b"], axis_font_size=16.0)
    panel = _plotly_panel(shape)
    for col in range(2):
        Line([0, 1, 2], [0, 1, 0]).render_plotly(_cell(panel, 0, col))
    layout = panel.figure_panel().fig().layout
    for axis in (layout.xaxis, layout.xaxis2, layout.yaxis, layout.yaxis2):
        assert axis.tickfont.size == 16.0
        assert axis.title.font.size == 16.0


def test_plotly_builder_without_axis_font_size_keeps_default() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    Line([0, 1, 2], [0, 1, 0]).render_plotly(_cell(panel, 0, 0))
    assert panel.figure_panel().fig().layout.xaxis.tickfont.size is None


def test_plotly_builder_keeps_grouped_violins() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2))
    for col in range(2):
        GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA).render_plotly(
            _cell(panel, 0, col)
        )
    assert panel.figure_panel().fig().layout.violinmode == "group"


@pytest.mark.plotly
def test_plotly_builder_scales_violins_per_trace_not_per_figure() -> None:
    panel = _plotly_panel(GridShape(rows=2, cols=1))
    for row in range(2):
        GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA).render_plotly(
            _cell(panel, row, 0)
        )
    violins = [trace for trace in panel.figure_panel().fig().data if trace.type == "violin"]
    scale_groups = [trace.scalegroup for trace in violins]
    assert len(violins) == 4
    assert all(scale_groups) and len(set(scale_groups)) == len(violins)


@pytest.mark.plotly
def test_plotly_builder_aligns_violins_within_their_cell() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2))
    for col in range(2):
        GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA).render_plotly(
            _cell(panel, 0, col)
        )
    violins = [trace for trace in panel.figure_panel().fig().data if trace.type == "violin"]
    by_cell: dict[str, list[str]] = {}
    for trace in violins:
        by_cell.setdefault(trace.alignmentgroup, []).append(trace.offsetgroup)
    assert len(by_cell) == 2
    assert all(groups == ["c0", "c1"] for groups in by_cell.values())


@pytest.mark.plotly
def test_plotly_builder_keeps_explicit_box_and_violin_groups(go: ModuleType) -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    _cell(panel, 0, 0).fig().add_trace(
        go.Violin(y=[0.0, 1.0], scalegroup="mine", alignmentgroup="align", offsetgroup="off")
    )
    _cell(panel, 0, 0).fig().add_trace(go.Box(y=[0.0, 1.0]))
    violin, box = panel.figure_panel().fig().data
    assert (violin.scalegroup, violin.alignmentgroup, violin.offsetgroup) == (
        "mine",
        "align",
        "off",
    )
    # An unnamed box gets its position in the cell as offset group and no scale group.
    assert (box.alignmentgroup, box.offsetgroup) == ("cell-1-1", "1")


@pytest.mark.plotly
def test_plotly_builder_leaves_non_distribution_traces_ungrouped() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    Line([0, 1], [0, 1]).render_plotly(_cell(panel, 0, 0))
    (line,) = panel.figure_panel().fig().data
    assert {"alignmentgroup", "offsetgroup", "scalegroup"}.isdisjoint(line.to_plotly_json())


def test_plotly_builder_keeps_box_mode_and_stacked_bars() -> None:
    panel = _plotly_panel(GridShape(rows=2, cols=1))
    GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA, kind="box").render_plotly(
        _cell(panel, 0, 0)
    )
    StackedHistogram([[0, 1], [1, 1]], bins=[-0.5, 0.5, 1.5]).render_plotly(_cell(panel, 1, 0))
    layout = panel.figure_panel().fig().layout
    assert (layout.boxmode, layout.barmode) == ("group", "stack")


def test_plotly_builder_keeps_cell_axis_range_and_hidden_ticks() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2, distribution_row=True))
    Line([0, 1], [0, 1]).render_plotly(_cell(panel, 0, 1))
    _cell(panel, 0, 1).fig().update_yaxes(showticklabels=False)
    Scatter([0, 1], [1, 2]).render_plotly(_distribution(panel, 0))
    _distribution(panel, 0).fig().update_yaxes(range=[0.0, 2.5])
    layout = panel.figure_panel().fig().layout
    # Axes are numbered row-major: yaxis2 is cell (0, 1), yaxis3 the column-1 distribution.
    assert list(layout.yaxis3.range) == [0.0, 2.5]
    assert layout.yaxis2.showticklabels is False


def test_plotly_builder_does_not_copy_grid_placement() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2))
    _cell(panel, 0, 1).fig().update_xaxes(anchor="free", domain=[0.0, 0.1], title_text="t")
    layout = panel.figure_panel().fig().layout
    assert layout.xaxis2.anchor == "y2"
    assert layout.xaxis2.domain[0] > 0.4
    assert layout.xaxis2.title.text == "t"


def test_plotly_builder_legend_one_entry_per_group() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=3))
    for col in range(3):
        GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA).render_plotly(
            _cell(panel, 0, col)
        )
    figure = panel.figure_panel().fig()
    shown = [trace.legendgroup for trace in figure.data if trace.showlegend]
    assert shown == ["c0", "c1"]
    assert figure.layout.showlegend is True


def test_plotly_builder_unlabelled_traces_stay_out_of_legend() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2))
    for col in range(2):
        Line([0, 1], [0, 1]).render_plotly(_cell(panel, 0, col))
    figure = panel.figure_panel().fig()
    assert all(trace.showlegend is False for trace in figure.data)
    assert figure.layout.showlegend is False


def test_plotly_builder_named_trace_without_group_gets_its_name_as_group(
    go: ModuleType,
) -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2))
    for col in range(2):
        _cell(panel, 0, col).fig().add_trace(go.Scatter(x=[0], y=[0], name="k", showlegend=True))
    figure = panel.figure_panel().fig()
    assert [(trace.legendgroup, trace.showlegend) for trace in figure.data] == [
        ("k", True),
        ("k", False),
    ]


def test_plotly_builder_figsize_sets_pixels() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1, figsize=(12.0, 3.5)))
    layout = panel.figure_panel().fig().layout
    assert (layout.width, layout.height) == (1200, 350)


def test_plotly_builder_without_figsize_autosizes() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    assert panel.figure_panel().fig().layout.width is None


def test_plotly_builder_hides_inner_tick_labels_like_matplotlib() -> None:
    panel = _plotly_panel(GridShape(rows=2, cols=2, shared_x=False))
    layout = panel.figure_panel().fig().layout
    # Cell (0, 1) is xaxis2/yaxis2: neither the bottom row nor the first column.
    assert layout.xaxis2.showticklabels is False
    assert layout.yaxis2.showticklabels is False
    assert layout.xaxis3.showticklabels is None and layout.yaxis3.showticklabels is None


def test_plotly_builder_distribution_row_keeps_own_y_axis() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=2, distribution_row=True, shared_y=True))
    layout = panel.figure_panel().fig().layout
    assert layout.yaxis2.matches == "y"  # the main row shares y
    assert layout.yaxis4.matches is None  # the distribution row does not


def test_plotly_builder_shared_x_shares_explicit_ticks_along_column() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1, distribution_row=True))
    GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA).render_plotly(_cell(panel, 0, 0))
    Scatter([0, 1], [0, 0]).render_plotly(_distribution(panel, 0))
    layout = panel.figure_panel().fig().layout
    assert list(layout.xaxis2.ticktext) == ["a", "b"]  # bottom axis shows the labels


def test_plotly_builder_unshared_x_keeps_ticks_per_cell() -> None:
    panel = _plotly_panel(GridShape(rows=2, cols=1, shared_x=False))
    GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA).render_plotly(_cell(panel, 0, 0))
    assert panel.figure_panel().fig().layout.xaxis2.ticktext is None


def test_plotly_builder_html_and_json_export() -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    Line([0, 1, 2], [0, 1, 0]).render_plotly(_cell(panel, 0, 0))
    assert json.loads(panel.to_bytes("json"))["data"][0]["type"] == "scatter"
    assert b"<html>" in panel.to_bytes("html", include_plotlyjs=False)


def test_plotly_builder_save(tmp_path: Path, static_export: None) -> None:
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    Line([0, 1, 2], [0, 1, 0]).render_plotly(_cell(panel, 0, 0))
    path = tmp_path / "grid.png"
    panel.save(str(path))
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plotly_builder_without_plotly_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.setitem(sys.modules, "plotly.subplots", None)
    with pytest.raises(ImportError, match=r"fgx\[plotly\]"):
        PlotlyFigureBuilder().build(GridShape(rows=1, cols=1))


def test_plotly_builder_grid_colors_match_series(go: ModuleType) -> None:
    colors = [Color.from_name("red"), Color.from_name("blue")]
    panel = _plotly_panel(GridShape(rows=1, cols=1))
    GroupedDistribution(["a", "b"], ["c0", "c1"], _GROUP_DATA, colors=colors).render_plotly(
        _cell(panel, 0, 0)
    )
    fills = [trace.fillcolor for trace in panel.figure_panel().fig().data]
    assert fills == ["rgba(255, 0, 0, 1.000)", "rgba(0, 0, 255, 1.000)"]


# ---------------------------------------------------------------------------
# PanelGrid layout accessors and figure decorations
# ---------------------------------------------------------------------------


def _mpl_grid(rows: int = 2, cols: int = 2, distribution: bool = True) -> MatplotlibPanelGrid:
    return MatplotlibFigureBuilder().build(
        GridShape(rows=rows, cols=cols, distribution_row=distribution)
    )


def _axes(panel: object) -> object:
    assert isinstance(panel, MatplotlibPanel)
    return panel.ax()


def test_panel_grid_counts_rows_and_columns() -> None:
    grid = _mpl_grid(rows=3, cols=2)
    assert (grid.rows(), grid.cols()) == (3, 2)
    assert len(grid.all_cells()) == 3 * 2 + 2
    assert len(grid.first_column()) == 3 + 1
    plt.close("all")


def test_panel_grid_without_distribution_row_edge_case() -> None:
    grid = _mpl_grid(rows=1, cols=1, distribution=False)
    assert grid.all_cells() == [grid.cell(0, 0)]
    assert grid.first_column() == [grid.cell(0, 0)]
    plt.close("all")


def test_matplotlib_grid_shares_the_distribution_y_range() -> None:
    grid = _mpl_grid(rows=1, cols=2)
    Scatter([0, 1], [0, 1]).render_matplotlib(grid.distribution_cell(0))
    Scatter([0, 1], [0, 4]).render_matplotlib(grid.distribution_cell(1))
    grid.share_distribution_y(0.5)
    for col in range(2):
        assert _axes(grid.distribution_cell(col)).get_ylim() == (0.0, 8.0)
    plt.close("all")


def test_matplotlib_grid_gathers_one_legend() -> None:
    grid = _mpl_grid(rows=1, cols=2, distribution=False)
    _axes(grid.cell(0, 0)).plot([0, 1], [0, 1], label="a")
    _axes(grid.cell(0, 1)).plot([0, 1], [1, 0], label="b")
    _axes(grid.cell(0, 1)).plot([0, 1], [1, 1], label="a")
    grid.gather_legend(0, 1)
    legend = _axes(grid.cell(0, 1)).get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["a", "b"]
    assert _axes(grid.cell(0, 0)).get_legend() is None
    plt.close("all")


def test_matplotlib_grid_without_labelled_drawing_draws_no_legend_edge_case() -> None:
    grid = _mpl_grid(rows=1, cols=1, distribution=False)
    grid.gather_legend(0, 0)
    assert _axes(grid.cell(0, 0)).get_legend() is None
    plt.close("all")


def test_matplotlib_grid_resizes_legends() -> None:
    grid = _mpl_grid(rows=1, cols=1, distribution=False)
    _axes(grid.cell(0, 0)).plot([0, 1], [0, 1], label="a")
    _axes(grid.cell(0, 0)).legend()
    grid.resize_legends(17.0)
    texts = _axes(grid.cell(0, 0)).get_legend().get_texts()
    assert [text.get_fontsize() for text in texts] == [17.0]
    plt.close("all")


def test_matplotlib_grid_panel_labels_and_column_titles() -> None:
    grid = _mpl_grid(rows=1, cols=2)
    grid.set_panel_labels(["a)", "b)"], 12.0)
    grid.set_column_titles(["left", "right"], 14.0)
    assert _axes(grid.cell(0, 0)).get_ylabel() == "a)"
    assert _axes(grid.distribution_cell(0)).get_ylabel() == "b)"
    assert [_axes(grid.cell(0, col)).get_title() for col in range(2)] == ["left", "right"]
    plt.close("all")


def test_matplotlib_grid_column_titles_need_one_per_column() -> None:
    grid = _mpl_grid(rows=1, cols=2)
    with pytest.raises(ValueError):
        grid.set_column_titles(["only one"], 14.0)
    plt.close("all")


def test_plotly_grid_shares_the_distribution_y_range(go: ModuleType) -> None:
    grid = _plotly_panel(GridShape(rows=1, cols=2, distribution_row=True))
    _distribution(grid, 0).add_headroom(0.5, data_max=1.0)
    _distribution(grid, 1).add_headroom(0.5, data_max=4.0)
    grid.share_distribution_y(0.5)
    for col in range(2):
        assert list(_distribution(grid, col).fig().layout.yaxis.range) == [0.0, 8.0]


def test_plotly_grid_decorations_act_on_the_merged_figure(go: ModuleType) -> None:
    grid = _plotly_panel(GridShape(rows=1, cols=2))
    grid.gather_legend(0, 1)
    grid.resize_legends(15.0)
    grid.set_panel_labels(["a)"], 16.0)
    grid.set_column_titles(["left", "right"], 16.0)
    figure = grid.figure_panel().fig()
    assert figure.layout.legend.font.size == 15.0
    assert figure.layout.legend.xanchor == "right"
    texts = [annotation.text for annotation in figure.layout.annotations]
    assert texts == ["a)", "left", "right"]


def test_plotly_grid_shared_y_without_ranges_changes_nothing_edge_case(go: ModuleType) -> None:
    grid = _plotly_panel(GridShape(rows=1, cols=1, distribution_row=True))
    grid.share_distribution_y(0.5)
    assert _distribution(grid, 0).fig().layout.yaxis.range is None


def test_plotly_builder_merges_a_figure_into_a_subplot_cell(go: ModuleType) -> None:
    from plotly.subplots import make_subplots

    master = make_subplots(rows=1, cols=2)
    staging = go.Figure()
    Line([0, 1], [0, 1]).render_plotly(PlotlyPanel(staging))
    staging.update_xaxes(range=[-1.0, 2.0])
    PlotlyFigureBuilder.merge_cell(master, staging, 1, 2)
    assert master.data[0].xaxis == "x2"
    assert list(master.layout.xaxis2.range) == [-1.0, 2.0]


def test_plotly_builder_merge_into_a_missing_cell_raises(go: ModuleType) -> None:
    from plotly.subplots import make_subplots

    master = make_subplots(rows=1, cols=1)
    staging = go.Figure()
    Line([0, 1], [0, 1]).render_plotly(PlotlyPanel(staging))
    with pytest.raises(Exception):  # noqa: B017 - plotly raises its own error types
        PlotlyFigureBuilder.merge_cell(master, staging, 3, 3)
