"""Plotly grid builder using make_subplots with per-cell staging figures."""

from __future__ import annotations

from typing import Any

from fgx.visualizing._shared import require_make_subplots, require_plotly
from fgx.visualizing.composing.FigureBuilder import FigureBuilder
from fgx.visualizing.composing.GridShape import GridShape
from fgx.visualizing.composing.PlotlyPanelGrid import PlotlyPanelGrid
from fgx.visualizing.elementing.paneling import Panel, PlotlyPanel

_PIXELS_PER_INCH = 100.0
"""Plotly pixels per ``GridShape.figsize`` inch (matplotlib's default dpi)."""

_FIGURE_LAYOUT_KEYS = (
    "barmode",
    "bargap",
    "bargroupgap",
    "boxmode",
    "boxgap",
    "boxgroupgap",
    "violinmode",
    "violingap",
    "violingroupgap",
)
"""Figure-wide layout settings a cell may set (e.g. grouped violins, stacked bars)."""

_GRID_AXIS_KEYS = frozenset(
    {"anchor", "domain", "matches", "overlaying", "position", "scaleanchor", "scaleratio", "side"}
)
"""Axis placement settings owned by the grid; never copied from a cell."""

_TICK_KEYS = ("tickmode", "tickvals", "ticktext")
"""Explicit tick settings that shared axes share (as matplotlib shares tick formatters)."""


class PlotlyFigureBuilder(FigureBuilder):
    """Build a grid of staging :class:`PlotlyPanel` cells merged into one figure.

    Because elementing's plotly elements add traces to a whole figure, each cell
    renders into its own staging figure; the merge into the master
    ``make_subplots`` figure at the correct ``(row, col)`` happens during
    :meth:`PanelGrid.figure_panel`. The merge keeps the per-cell layout that matters:

    - every trace, placed in its cell;
    - figure-wide grouping settings (``barmode``, ``boxmode``, ``violinmode``
      and their gaps), so grouped violins/boxes and stacked bars stay grouped;
    - the cell's x/y axis settings (e.g. the ``range`` headroom, tick values and
      labels, hidden tick labels), applied to that cell's axes; on shared axes,
      explicit ticks are shared along the column (x) or main row (y), like
      matplotlib's shared tick formatters;
    - legends: a trace is listed only when it sets ``showlegend=True``, and each
      legend group (the trace's ``legendgroup``, else its ``name``) is listed
      once; the figure legend is shown only when there is an entry;
    - box and violin traces stay local to their cell: unless a trace sets them,
      its ``alignmentgroup`` is the cell, its ``offsetgroup`` its legend group
      (else its name) and, for a violin, its ``scalegroup`` is the trace itself.
      Otherwise plotly groups every box/violin of the figure together, and one
      very narrow violin in any cell would flatten all the others.

    As on matplotlib, inner tick labels are hidden (x tick labels on every row
    but the bottom one, y tick labels on every column but the first), the
    distribution row keeps its own y axis per column, and
    ``GridShape.figsize`` (inches) sets the figure size at 100 pixels per inch.
    """

    def build(self, shape: GridShape) -> PlotlyPanelGrid:
        """Create the master figure and return its grid of staging cells.

        Args:
            shape: Grid description (rows, columns, distribution row, sharing,
                size and labels).

        Returns:
            The :class:`PanelGrid`; its :meth:`PanelGrid.figure_panel` merges the cells.

        Raises:
            ImportError: If plotly is not installed.
        """
        make_subplots = require_make_subplots()
        go = require_plotly()
        total_rows = shape.total_rows()
        heights = shape.resolved_row_heights()
        spacing = (
            shape.vertical_spacing
            if shape.vertical_spacing is not None
            else min(0.06, 0.6 / max(total_rows, 1))
        )
        master = make_subplots(
            rows=total_rows,
            cols=shape.cols,
            shared_xaxes=shape.shared_x,
            # "all" is linked below, so the distribution row stays independent.
            shared_yaxes=shape.shared_y is True,
            row_heights=heights,
            vertical_spacing=spacing,
            horizontal_spacing=0.03,
        )
        master.update_layout(margin={"l": 55, "r": 15, "t": 25, "b": 45}, showlegend=False)
        if shape.figsize is not None:
            master.update_layout(
                width=round(shape.figsize[0] * _PIXELS_PER_INCH),
                height=round(shape.figsize[1] * _PIXELS_PER_INCH),
            )
        _link_y_axes(master, shape, total_rows)

        staging: dict[tuple[int, int], Any] = {}
        distribution_staging: dict[int, Any] = {}
        cells: dict[tuple[int, int], Panel] = {}
        distribution_cells: dict[int, Panel] = {}

        for col in range(shape.cols):
            for row in range(shape.rows):
                figure = go.Figure()
                staging[(row, col)] = figure
                cells[(row, col)] = PlotlyPanel(figure)
            if shape.distribution_row:
                figure = go.Figure()
                distribution_staging[col] = figure
                distribution_cells[col] = PlotlyPanel(figure)

        def finalize() -> None:
            placed = [(figure, row + 1, col + 1) for (row, col), figure in staging.items()]
            placed += [
                (figure, total_rows, col + 1) for col, figure in distribution_staging.items()
            ]
            legend_keys: set[str] = set()
            for figure, row, col in placed:
                _merge(master, figure, row, col, legend_keys)
            _share_ticks(master, placed, shape)
            _apply_labels(master, shape, total_rows)
            master.update_layout(showlegend=any(trace.showlegend for trace in master.data))

        return PlotlyPanelGrid(
            cells=cells,
            distribution_cells=distribution_cells,
            panel_factory=lambda: PlotlyPanel(master),
            finalize=finalize,
        )

    @staticmethod
    def merge_cell(master: Any, staging: Any, row: int, col: int) -> None:
        """Copy a figure drawn on its own into one cell of a subplot figure.

        The traces, the figure-wide grouping settings and the axis settings of
        ``staging`` go to the cell ``(row, col)`` of ``master`` (a figure made
        with ``make_subplots``), as the cells of a built grid do. A trace joins
        the legend only when it asks to and its legend group is not listed yet.

        Args:
            master: The subplot figure that receives the cell.
            staging: The figure drawn on its own.
            row: One-based row of the cell, as plotly counts.
            col: One-based column of the cell, as plotly counts.
        """
        listed = {
            trace.legendgroup if trace.legendgroup is not None else trace.name
            for trace in master.data
            if trace.showlegend is True
        }
        _merge(master, staging, row, col, {str(key) for key in listed if key is not None})


def _merge(master: Any, staging: Any, row: int, col: int, legend_keys: set[str]) -> None:
    """Copy one staging figure (traces, figure-wide modes, axis settings) into its cell."""
    traces = list(staging.data)
    if traces:
        master.add_traces(traces, rows=[row] * len(traces), cols=[col] * len(traces))
        for index, trace in enumerate(master.data[-len(traces) :]):
            _resolve_legend(trace, legend_keys)
            _isolate_distribution_groups(trace, f"cell-{row}-{col}", index)
    layout = staging.layout
    for key in _FIGURE_LAYOUT_KEYS:
        value = layout[key]
        if value is not None:
            master.layout[key] = value
    x_settings = _axis_settings(layout.xaxis)
    if x_settings:
        master.update_xaxes(x_settings, row=row, col=col)
    y_settings = _axis_settings(layout.yaxis)
    if y_settings:
        master.update_yaxes(y_settings, row=row, col=col)


def _resolve_legend(trace: Any, legend_keys: set[str]) -> None:
    """List ``trace`` in the legend only if it asks to and its group is not listed yet."""
    if trace.showlegend is not True:
        trace.showlegend = False
        return
    key = trace.legendgroup if trace.legendgroup is not None else trace.name
    if key is None:
        return
    if trace.legendgroup is None:
        trace.legendgroup = key
    if key in legend_keys:
        trace.showlegend = False
    else:
        legend_keys.add(key)


def _isolate_distribution_groups(trace: Any, cell_key: str, index: int) -> None:
    """Keep the grouping and the width scaling of a box/violin trace inside its cell.

    plotly lays out grouped boxes and violins per ``alignmentgroup`` /
    ``offsetgroup`` and scales violin widths per ``scalegroup``; left unset,
    every box/violin trace of the merged figure shares one group, so the slot
    width depends on the traces of other cells and the narrowest violin of the
    whole figure sets the width scale of all of them. Values a trace sets are
    kept.

    Args:
        trace: A trace already placed in the master figure.
        cell_key: Identifier of the trace's cell, unique within the figure.
        index: Position of the trace within its cell.
    """
    if trace.type not in ("box", "violin"):
        return
    if not trace.alignmentgroup:
        trace.alignmentgroup = cell_key
    if not trace.offsetgroup:
        group = trace.legendgroup or trace.name
        trace.offsetgroup = str(group) if group else str(index)
    if trace.type == "violin" and not trace.scalegroup:
        trace.scalegroup = f"{cell_key}-{index}"


def _axis_settings(axis: Any) -> dict[str, Any]:
    """Return the settings a cell made on one of its axes, minus grid placement keys."""
    settings: dict[str, Any] = axis.to_plotly_json()
    return {key: value for key, value in settings.items() if key not in _GRID_AXIS_KEYS}


def _tick_settings(axis: Any) -> dict[str, Any]:
    """Return the explicit tick settings (mode, values, labels) set on an axis."""
    return {key: axis[key] for key in _TICK_KEYS if axis[key] is not None}


def _link_y_axes(master: Any, shape: GridShape, total_rows: int) -> None:
    """Link the y axes that ``shape.shared_y`` shares; the distribution row stays independent.

    ``True`` keeps plotly's per-row sharing and frees the distribution row;
    ``"all"`` makes every main cell follow the first one.
    """
    if shape.shared_y is True and shape.distribution_row:
        master.update_yaxes(matches=None, row=total_rows)
    if shape.shared_y == "all":
        for row in range(1, shape.rows + 1):
            for col in range(1, shape.cols + 1):
                if (row, col) != (1, 1):
                    master.update_yaxes(matches="y", row=row, col=col)


def _share_ticks(master: Any, placed: list[tuple[Any, int, int]], shape: GridShape) -> None:
    """Give shared axes the explicit ticks set by any cell along them.

    With ``shared_x`` a column's x axes share the ticks set in any of its cells
    (including the distribution cell); with ``shared_y`` a main row's y axes
    share the ticks set in any of its cells. The last cell setting them wins.
    """
    if shape.shared_x:
        column_ticks: dict[int, dict[str, Any]] = {}
        for figure, _, col in placed:
            column_ticks.setdefault(col, {}).update(_tick_settings(figure.layout.xaxis))
        for col, ticks in column_ticks.items():
            if ticks:
                master.update_xaxes(ticks, col=col)
    if shape.shared_y:
        row_ticks: dict[int, dict[str, Any]] = {}
        for figure, row, _ in placed:
            if row <= shape.rows:
                row_ticks.setdefault(row, {}).update(_tick_settings(figure.layout.yaxis))
        for row, ticks in row_ticks.items():
            if ticks:
                master.update_yaxes(ticks, row=row)


def _hide_inner_tick_labels(master: Any, shape: GridShape, total_rows: int) -> None:
    """Hide the x tick labels above the bottom row and the y tick labels right of column 1."""
    for row in range(1, total_rows + 1):
        for col in range(1, shape.cols + 1):
            if row != total_rows:
                master.update_xaxes(showticklabels=False, row=row, col=col)
            if col != 1:
                master.update_yaxes(showticklabels=False, row=row, col=col)


def _apply_labels(master: Any, shape: GridShape, total_rows: int) -> None:
    """Hide inner tick labels and draw axis labels only on the outer plots."""
    _hide_inner_tick_labels(master, shape, total_rows)
    if shape.axis_font_size is not None:
        for update_axes in (master.update_xaxes, master.update_yaxes):
            update_axes(tickfont_size=shape.axis_font_size, title_font_size=shape.axis_font_size)
    if shape.col_labels is not None:
        for col, label in enumerate(shape.col_labels):
            master.update_xaxes(title_text=label, row=total_rows, col=col + 1)
    if shape.row_labels is not None:
        for row, label in enumerate(shape.row_labels):
            master.update_yaxes(title_text=label, row=row + 1, col=1)
