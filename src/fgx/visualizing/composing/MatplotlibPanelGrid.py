"""Grid of matplotlib cell panels over one figure, with its figure decorations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from fgx.visualizing._shared import finite_max
from fgx.visualizing.composing.PanelGrid import PanelGrid
from fgx.visualizing.elementing.paneling import MatplotlibPanel, Panel

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_TITLE_SIZE = "large"
"""Default font size of the column titles and panel labels (matplotlib's title size)."""


class MatplotlibPanelGrid(PanelGrid):
    """A :class:`PanelGrid` of :class:`MatplotlibPanel` cells sharing one pyplot figure.

    Built by :class:`MatplotlibFigureBuilder`. Its decorations act on the axes
    of the cells right away.
    """

    def share_distribution_y(self, factor: float) -> None:
        """Give every distribution cell the y range of the tallest drawing among them.

        The tallest drawing is read from the axes' data limits, so it covers bars
        and overlaid curves.

        Args:
            factor: Headroom: the tallest drawing fills ``1 - factor`` of the
                height.
        """
        axes = _axes(self._distribution_cells.values())
        ymax = finite_max([float(ax.dataLim.ymax) for ax in axes])
        if ymax <= 0.0:
            return
        top = ymax / (1.0 - factor) if 0.0 < factor < 1.0 else ymax
        for ax in axes:
            ax.set_ylim(0.0, top)

    def gather_legend(self, row: int, col: int) -> None:
        """Gather every legend entry of the figure into one legend on a cell.

        The entries of the existing legends and the labelled artists (e.g.
        stacked class areas) are listed once per label, in order of first
        appearance; the existing legends are removed. Nothing is drawn when
        there is no entry.

        Args:
            row: Zero-based main row of the cell that holds the legend.
            col: Zero-based column of that cell.
        """
        entries: dict[str, Any] = {}
        for axes in _axes(self.all_cells()):
            legend = axes.get_legend()
            if legend is not None:
                for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=False):
                    entries.setdefault(text.get_text(), handle)
                legend.remove()
            handles, labels = axes.get_legend_handles_labels()
            for handle, label in zip(handles, labels, strict=True):
                entries.setdefault(label, handle)
        targets = _axes([self.cell(row, col)])
        if entries and targets:
            targets[0].legend(
                list(entries.values()),
                list(entries.keys()),
                loc="upper right",
                fontsize="x-small",
                framealpha=0.6,
            )

    def resize_legends(self, size: float) -> None:
        """Set the text size of the legend of every cell that has one.

        Args:
            size: Font size in points.
        """
        for axes in _axes(self.all_cells()):
            legend = axes.get_legend()
            if legend is None:
                continue
            for text in legend.get_texts():
                text.set_fontsize(size)
            legend.get_title().set_fontsize(size)

    def set_panel_labels(self, texts: Sequence[str], size: float | str | None = None) -> None:
        """Write the labels, horizontally, as the y labels of the first-column cells.

        Args:
            texts: One label per rendered row (extra texts are ignored).
            size: Font size in points, or a matplotlib size name;
                ``"large"`` (the title size) when ``None``.
        """
        size = _TITLE_SIZE if size is None else size
        for axes, text in zip(_axes(self.first_column()), texts, strict=False):
            axes.set_ylabel(text, rotation=0, ha="right", va="center", labelpad=12, fontsize=size)

    def set_column_titles(self, titles: Sequence[str], size: float | str | None = None) -> None:
        """Write the titles over the top cell of every column.

        Args:
            titles: One title per column, left to right.
            size: Font size in points, or a matplotlib size name;
                ``"large"`` (the title size) when ``None``.
        """
        size = _TITLE_SIZE if size is None else size
        top_row = [self.cell(0, col) for col in range(self.cols())]
        for axes, title in zip(_axes(top_row), titles, strict=True):
            axes.set_title(title, fontsize=size)


def _axes(panels: Iterable[Panel]) -> list[Axes]:
    """Return the axes of the matplotlib panels among ``panels``."""
    return [panel.ax() for panel in panels if isinstance(panel, MatplotlibPanel)]
