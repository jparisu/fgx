"""Plotly grid builder using make_subplots with per-cell staging figures."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fgx.visualizing.composing.FigureBuilder import FigureBuilder
from fgx.visualizing.composing.GridShape import GridShape
from fgx.visualizing.composing.PanelGrid import PanelGrid
from fgx.visualizing.elementing.canvasing import Canvas, PlotlyCanvas


class PlotlyFigureBuilder(FigureBuilder):
    """Build a grid of staging :class:`PlotlyCanvas` cells merged into one figure.

    Because elementing's plotly elements add traces to a whole figure, each cell
    renders into its own staging figure; the merge into the master
    ``make_subplots`` figure at the correct ``(row, col)`` happens during
    :meth:`PanelGrid.canvas`.
    """

    def build(self, shape: GridShape) -> PanelGrid:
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
            shared_yaxes=shape.shared_y,
            row_heights=heights,
            vertical_spacing=spacing,
            horizontal_spacing=0.03,
        )
        master.update_layout(margin={"l": 55, "r": 15, "t": 25, "b": 45}, showlegend=False)

        staging: dict[tuple[int, int], go.Figure] = {}
        distribution_staging: dict[int, go.Figure] = {}
        cells: dict[tuple[int, int], Canvas] = {}
        distribution_cells: dict[int, Canvas] = {}

        for col in range(shape.cols):
            for row in range(shape.rows):
                figure = go.Figure()
                staging[(row, col)] = figure
                cells[(row, col)] = PlotlyCanvas(figure)
            if shape.distribution_row:
                figure = go.Figure()
                distribution_staging[col] = figure
                distribution_cells[col] = PlotlyCanvas(figure)

        def finalize() -> None:
            for (row, col), figure in staging.items():
                _merge(master, figure, row + 1, col + 1)
            for col, figure in distribution_staging.items():
                _merge(master, figure, total_rows, col + 1)
            _apply_labels(master, shape, total_rows)

        return PanelGrid(
            cells=cells,
            distribution_cells=distribution_cells,
            canvas_factory=lambda: PlotlyCanvas(master),
            finalize=finalize,
        )


def _merge(master: Any, staging: Any, row: int, col: int) -> None:
    for trace in staging.data:
        master.add_trace(trace, row=row, col=col)
    barmode = staging.layout.barmode
    if barmode is not None:
        master.update_layout(barmode=barmode)


def _apply_labels(master: Any, shape: GridShape, total_rows: int) -> None:
    if shape.axis_font_size is not None:
        for update_axes in (master.update_xaxes, master.update_yaxes):
            update_axes(tickfont_size=shape.axis_font_size, title_font_size=shape.axis_font_size)
    if shape.col_labels is not None:
        for col, label in enumerate(shape.col_labels):
            master.update_xaxes(title_text=label, row=total_rows, col=col + 1)
    if shape.row_labels is not None:
        for row, label in enumerate(shape.row_labels):
            master.update_yaxes(title_text=label, row=row + 1, col=1)
