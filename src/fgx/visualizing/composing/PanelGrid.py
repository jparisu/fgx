"""A built grid of cell panels over one backend figure."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from fgx.visualizing.elementing.paneling import Panel


class PanelGrid(ABC):
    """Indexable grid of cell :class:`Panel` objects over a single figure.

    Created by a :class:`FigureBuilder`. Cells are addressed by ``(row, col)``;
    an optional per-column distribution cell sits under each column. The
    whole-figure :class:`Panel` (for ``save`` / ``to_bytes`` / ``show``) is
    obtained from :meth:`figure_panel`, which first runs any backend
    finalization step (the plotly staging-to-master merge).

    The figure decorations that span several cells (one legend, panel labels,
    column titles, one y range for the distribution row) are methods of the
    backend subclasses :class:`MatplotlibPanelGrid` and
    :class:`PlotlyPanelGrid`.
    """

    def __init__(
        self,
        cells: dict[tuple[int, int], Panel],
        distribution_cells: dict[int, Panel],
        panel_factory: Callable[[], Panel],
        finalize: Callable[[], None] | None = None,
    ) -> None:
        """Store the cell panels and the whole-figure hooks.

        Args:
            cells: Main-cell panels keyed by ``(row, col)``.
            distribution_cells: Distribution-row panels keyed by column.
            panel_factory: Returns the whole-figure panel.
            finalize: Optional one-shot step run before the whole-figure panel
                is first returned (e.g. the plotly staging-to-master merge).
        """
        self._cells = cells
        self._distribution_cells = distribution_cells
        self._panel_factory = panel_factory
        self._finalize = finalize
        self._finalized = False

    def rows(self) -> int:
        """Return the number of main rows."""
        return 1 + max((row for row, _ in self._cells), default=-1)

    def cols(self) -> int:
        """Return the number of columns."""
        return 1 + max((col for _, col in self._cells), default=-1)

    def cell(self, row: int, col: int) -> Panel:
        """Return the panel for the main cell at ``(row, col)``."""
        return self._cells[(row, col)]

    def distribution_cell(self, col: int) -> Panel | None:
        """Return the distribution-row panel for ``col``, or ``None`` if absent."""
        return self._distribution_cells.get(col)

    def all_cells(self) -> list[Panel]:
        """Return every cell: the main cells row by row, then the distribution row."""
        cells = [self._cells[key] for key in sorted(self._cells)]
        cells += [self._distribution_cells[col] for col in sorted(self._distribution_cells)]
        return cells

    def first_column(self) -> list[Panel]:
        """Return the first cell of every rendered row, the distribution row last."""
        cells = [self.cell(row, 0) for row in range(self.rows())]
        distribution = self.distribution_cell(0)
        if distribution is not None:
            cells.append(distribution)
        return cells

    def figure_panel(self) -> Panel:
        """Return the whole-figure panel, finalizing the backend figure first."""
        if self._finalize is not None and not self._finalized:
            self._finalize()
            self._finalized = True
        return self._panel_factory()

    def save(self, path: str | os.PathLike[str], **kwargs: Any) -> None:
        """Finalize and persist the whole figure; the file suffix selects the format.

        Args:
            path: Destination file path (see :meth:`Panel.save`).
            **kwargs: Backend-specific export options (e.g. ``dpi`` on
                matplotlib).
        """
        self.figure_panel().save(path, **kwargs)

    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Finalize and encode the whole figure in memory.

        Args:
            format: Output format name (see the backend panel ``to_bytes``).
            **kwargs: Backend-specific export options.

        Returns:
            The encoded figure.
        """
        return self.figure_panel().to_bytes(format, **kwargs)

    def show(self) -> None:
        """Finalize and display the whole figure."""
        self.figure_panel().show()

    @abstractmethod
    def share_distribution_y(self, factor: float) -> None:
        """Give every distribution cell one y range: the tallest of them.

        Independent scaling rescales each histogram, so a bar of the same height
        means a different count per column. A shared range makes the columns
        comparable. Call it before the figure is finalized.

        Args:
            factor: Headroom: the tallest drawing fills ``1 - factor`` of the
                height.
        """

    @abstractmethod
    def gather_legend(self, row: int, col: int) -> None:
        """Show one legend for the whole figure, inside the cell ``(row, col)``.

        Args:
            row: Zero-based main row of the cell.
            col: Zero-based column of the cell.
        """

    @abstractmethod
    def resize_legends(self, size: float) -> None:
        """Set the text size of every legend.

        Args:
            size: Font size in points.
        """

    @abstractmethod
    def set_panel_labels(self, texts: Sequence[str], size: float | str | None = None) -> None:
        """Write a label left of the first cell of every row, horizontally.

        Args:
            texts: One label per rendered row, top to bottom (the
                distribution row last).
            size: Font size in points (or a matplotlib size name); the
                backend's title size when ``None``.
        """

    @abstractmethod
    def set_column_titles(self, titles: Sequence[str], size: float | str | None = None) -> None:
        """Write a title over every column.

        Args:
            titles: One title per column, left to right.
            size: Font size in points (or a matplotlib size name); the
                backend's title size when ``None``.
        """
