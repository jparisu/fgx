"""A built grid of cell canvases over one backend figure."""

from __future__ import annotations

from collections.abc import Callable

from fgx.visualizing.elementing.canvasing import Canvas


class PanelGrid:
    """Indexable grid of cell :class:`Canvas` objects over a single figure.

    Created by a :class:`FigureBuilder`. Cells are addressed by ``(row, col)``;
    an optional per-column distribution cell sits under each column. The
    whole-figure :class:`Canvas` (for ``save`` / ``show``) is obtained from
    :meth:`canvas`, which first runs any backend finalization step (the plotly
    staging-to-master merge).
    """

    def __init__(
        self,
        cells: dict[tuple[int, int], Canvas],
        distribution_cells: dict[int, Canvas],
        canvas_factory: Callable[[], Canvas],
        finalize: Callable[[], None] | None = None,
    ) -> None:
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

    def save(self, path: str) -> None:
        """Finalize and persist the whole figure."""
        self.canvas().save(path)

    def show(self) -> None:
        """Finalize and display the whole figure."""
        self.canvas().show()
