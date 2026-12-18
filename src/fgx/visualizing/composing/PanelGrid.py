"""A built grid of cell canvases over one backend figure."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from fgx.visualizing.elementing.canvasing import Canvas


class PanelGrid:
    """Indexable grid of cell :class:`Canvas` objects over a single figure.

    Created by a :class:`FigureBuilder`. Cells are addressed by ``(row, col)``;
    an optional per-column distribution cell sits under each column. The
    whole-figure :class:`Canvas` (for ``save`` / ``to_bytes`` / ``show``) is
    obtained from :meth:`canvas`, which first runs any backend finalization step
    (the plotly staging-to-master merge).
    """

    def __init__(
        self,
        cells: dict[tuple[int, int], Canvas],
        distribution_cells: dict[int, Canvas],
        canvas_factory: Callable[[], Canvas],
        finalize: Callable[[], None] | None = None,
    ) -> None:
        """Store the cell canvases and the whole-figure hooks.

        Args:
            cells: Main-cell canvases keyed by ``(row, col)``.
            distribution_cells: Distribution-row canvases keyed by column.
            canvas_factory: Returns the whole-figure canvas.
            finalize: Optional one-shot step run before the whole-figure canvas
                is first returned (e.g. the plotly staging-to-master merge).
        """
        self._cells = cells
        self._distribution_cells = distribution_cells
        self._canvas_factory = canvas_factory
        self._finalize = finalize
        self._finalized = False

    def cell(self, row: int, col: int) -> Canvas:
        """Return the canvas for the main cell at ``(row, col)``."""
        return self._cells[(row, col)]

    def distribution_cell(self, col: int) -> Canvas | None:
        """Return the distribution-row canvas for ``col``, or ``None`` if absent."""
        return self._distribution_cells.get(col)

    def canvas(self) -> Canvas:
        """Return the whole-figure canvas, finalizing the backend figure first."""
        if self._finalize is not None and not self._finalized:
            self._finalize()
            self._finalized = True
        return self._canvas_factory()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Finalize and persist the whole figure; the file suffix selects the format.

        Args:
            path: Destination file path (see :meth:`Canvas.save`).
        """
        self.canvas().save(path)

    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Finalize and encode the whole figure in memory.

        Args:
            format: Output format name (see the backend canvas ``to_bytes``).
            **kwargs: Backend-specific export options.

        Returns:
            The encoded figure.
        """
        return self.canvas().to_bytes(format, **kwargs)

    def show(self) -> None:
        """Finalize and display the whole figure."""
        self.canvas().show()
