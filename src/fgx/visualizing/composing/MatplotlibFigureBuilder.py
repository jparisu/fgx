"""Matplotlib grid builder using GridSpec."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fgx.visualizing.composing.FigureBuilder import FigureBuilder
from fgx.visualizing.composing.GridShape import GridShape
from fgx.visualizing.composing.MatplotlibPanelGrid import MatplotlibPanelGrid
from fgx.visualizing.elementing.paneling import MatplotlibPanel, Panel

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class MatplotlibFigureBuilder(FigureBuilder):
    """Build a grid of :class:`MatplotlibPanel` cells backed by one figure.

    Cells in a column share the x axis and (optionally) cells in a main row share
    the y axis; inner tick labels are hidden so only the outer plots carry ticks
    and axis labels. The figure uses constrained layout for tight spacing.
    """

    def build(self, shape: GridShape) -> MatplotlibPanelGrid:
        """Create the figure and return its grid of :class:`MatplotlibPanel` cells.

        Args:
            shape: Grid description (rows, columns, distribution row, sharing,
                size and labels).

        Returns:
            The :class:`MatplotlibPanelGrid` over one pyplot figure.
        """
        import matplotlib.pyplot as plt

        total_rows = shape.total_rows()
        heights = shape.resolved_row_heights()
        figsize = shape.figsize or (shape.cols * 4.0, sum(heights) * 2.4)
        figure = plt.figure(figsize=figsize, layout="constrained")
        grid_spec = figure.add_gridspec(total_rows, shape.cols, height_ratios=heights)

        axes_by_cell: dict[tuple[int, int], Axes] = {}
        cells: dict[tuple[int, int], Panel] = {}
        distribution_cells: dict[int, Panel] = {}
        column_anchors: list[Axes | None] = [None] * shape.cols
        row_anchors: list[Axes | None] = [None] * shape.rows

        for col in range(shape.cols):
            for row in range(shape.rows):
                share_x = column_anchors[col] if shape.shared_x else None
                if shape.shared_y == "all":
                    share_y = axes_by_cell.get((0, 0))
                else:
                    share_y = row_anchors[row] if shape.shared_y else None
                axes = figure.add_subplot(grid_spec[row, col], sharex=share_x, sharey=share_y)
                column_anchors[col] = column_anchors[col] or axes
                row_anchors[row] = row_anchors[row] or axes
                axes_by_cell[(row, col)] = axes
                cells[(row, col)] = MatplotlibPanel(axes)
            if shape.distribution_row:
                share_x = column_anchors[col] if shape.shared_x else None
                axes = figure.add_subplot(grid_spec[total_rows - 1, col], sharex=share_x)
                axes_by_cell[(total_rows - 1, col)] = axes
                distribution_cells[col] = MatplotlibPanel(axes)

        _apply_labels(axes_by_cell, shape, total_rows)
        reference = axes_by_cell[(0, 0)]

        return MatplotlibPanelGrid(
            cells=cells,
            distribution_cells=distribution_cells,
            panel_factory=lambda: MatplotlibPanel(reference),
        )


def _apply_labels(
    axes_by_cell: dict[tuple[int, int], Any], shape: GridShape, total_rows: int
) -> None:
    """Hide inner tick labels and draw axis labels only on the outer plots.

    With ``shape.axis_font_size`` set, every cell's axis labels and tick numbers
    use that size, including labels and ticks drawn later on the same axes.
    """
    bottom = total_rows - 1
    for (row, col), axes in axes_by_cell.items():
        if shape.axis_font_size is not None:
            axes.tick_params(axis="both", labelsize=shape.axis_font_size)
            axes.xaxis.label.set_fontsize(shape.axis_font_size)
            axes.yaxis.label.set_fontsize(shape.axis_font_size)
        if row != bottom:
            axes.tick_params(labelbottom=False)
        if col != 0:
            axes.tick_params(labelleft=False)
        if shape.col_labels is not None and row == bottom and col < len(shape.col_labels):
            axes.set_xlabel(shape.col_labels[col])
        if shape.row_labels is not None and col == 0 and row < len(shape.row_labels):
            axes.set_ylabel(shape.row_labels[row])
