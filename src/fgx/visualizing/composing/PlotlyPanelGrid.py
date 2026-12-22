"""Grid of plotly staging panels merged into one figure, with its figure decorations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import finite_max
from fgx.visualizing.composing.PanelGrid import PanelGrid
from fgx.visualizing.elementing.paneling import PlotlyPanel

_PANEL_LABEL_SHIFT = -45
"""Pixel offset of the panel labels from the left edge of the first column."""

_TITLE_SIZE = 16.0
"""Default font size of the column titles and panel labels (plotly's subplot-title size)."""


class PlotlyPanelGrid(PanelGrid):
    """A :class:`PanelGrid` of staging :class:`PlotlyPanel` cells merged into one figure.

    Built by :class:`PlotlyFigureBuilder`. Each cell draws on its own staging
    figure, merged into the whole figure by :meth:`figure_panel`.
    :meth:`share_distribution_y` acts on the staging figures, so call it before
    the merge; the other decorations act on the merged figure (they merge it
    first).
    """

    def share_distribution_y(self, factor: float) -> None:
        """Give every distribution cell the largest y range set on any of them.

        Each distribution cell sets its own range (with its headroom) on its
        staging figure; the largest top is applied to every cell.

        Args:
            factor: Unused: the ranges already hold their headroom.
        """
        figures = [
            panel.fig()
            for panel in self._distribution_cells.values()
            if isinstance(panel, PlotlyPanel)
        ]
        tops = [figure.layout.yaxis.range[1] for figure in figures if figure.layout.yaxis.range]
        top = finite_max(tops)
        if top <= 0.0:
            return
        for figure in figures:
            figure.update_yaxes(range=[0.0, top])

    def gather_legend(self, row: int, col: int) -> None:
        """Draw the figure legend inside the top-right corner of a cell.

        Args:
            row: Zero-based main row of the cell.
            col: Zero-based column of the cell.
        """
        figure = self._figure()
        subplot = figure.get_subplot(row + 1, col + 1)
        figure.update_layout(
            legend={
                "x": float(subplot.xaxis.domain[1]),
                "y": float(subplot.yaxis.domain[1]),
                "xanchor": "right",
                "yanchor": "top",
                "bgcolor": "rgba(255, 255, 255, 0.6)",
            }
        )

    def resize_legends(self, size: float) -> None:
        """Set the text size of the figure legend.

        Args:
            size: Font size in points.
        """
        self._figure().update_layout(legend_font_size=size)

    def set_panel_labels(self, texts: Sequence[str], size: float | str | None = None) -> None:
        """Write the labels as annotations left of each row's first cell.

        Args:
            texts: One label per rendered row, top to bottom.
            size: Font size in points; ``16`` (plotly's subplot-title size)
                when ``None``.
        """
        size = _TITLE_SIZE if size is None else size
        figure = self._figure()
        for row, text in enumerate(texts):
            figure.add_annotation(
                text=text,
                xref="x domain",
                yref="y domain",
                x=0.0,
                y=0.5,
                xanchor="right",
                yanchor="middle",
                xshift=_PANEL_LABEL_SHIFT,
                showarrow=False,
                font_size=size,
                row=row + 1,
                col=1,
            )
        figure.update_layout(margin_l=max(int(figure.layout.margin.l or 0), 90))

    def set_column_titles(self, titles: Sequence[str], size: float | str | None = None) -> None:
        """Write the titles as annotations over each column's top cell.

        Args:
            titles: One title per column, left to right.
            size: Font size in points; ``16`` (plotly's subplot-title size)
                when ``None``.
        """
        size = _TITLE_SIZE if size is None else size
        figure = self._figure()
        for col, title in enumerate(titles):
            figure.add_annotation(
                text=title,
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=1.0,
                xanchor="center",
                yanchor="bottom",
                yshift=4,
                showarrow=False,
                font_size=size,
                row=1,
                col=col + 1,
            )
        top = int(figure.layout.margin.t or 0)
        figure.update_layout(margin_t=max(top, int(25 + 1.6 * float(size))))

    def _figure(self) -> Any:
        """Return the merged plotly figure, merging the cells first if needed."""
        panel = self.figure_panel()
        assert isinstance(panel, PlotlyPanel)
        return panel.fig()
