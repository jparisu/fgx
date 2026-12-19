"""Description of a desired grid of subplot cells."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GridShape:
    """Backend-agnostic description of a subplot grid.

    Attributes:
        rows: Number of main (technique) rows.
        cols: Number of columns.
        distribution_row: Whether a shorter distribution row is appended at the
            bottom, one cell per column.
        row_heights: Optional relative heights, one per rendered row (main rows
            plus the distribution row when present). Defaults give the main rows
            equal weight and the distribution row a smaller weight.
        shared_x: Whether cells in the same column share the x axis.
        shared_y: Whether cells in the same main row share the y axis;
            ``"all"`` shares one y axis across every main cell. The
            distribution row is always independent.
        vertical_spacing: Optional vertical spacing between rows; a sensible
            backend default is used when omitted.
        figsize: Optional overall figure size in inches (matplotlib); a default
            derived from the grid size is used when omitted.
        col_labels: Optional per-column labels drawn on the bottom row only.
        row_labels: Optional per-main-row labels drawn on the left column only.
        axis_font_size: Optional font size (points) of the axis labels and tick
            numbers of every cell; the backend default is used when omitted.
    """

    rows: int
    cols: int
    distribution_row: bool = False
    row_heights: Sequence[float] | None = None
    shared_x: bool = True
    shared_y: bool | str = False
    vertical_spacing: float | None = None
    figsize: tuple[float, float] | None = None
    col_labels: Sequence[str] | None = None
    row_labels: Sequence[str] | None = None
    axis_font_size: float | None = None

    def total_rows(self) -> int:
        """Return the number of rendered rows, including any distribution row."""
        return self.rows + (1 if self.distribution_row else 0)

    def resolved_row_heights(self) -> list[float]:
        """Return relative row heights for every rendered row."""
        if self.row_heights is not None:
            heights = list(self.row_heights)
            if len(heights) != self.total_rows():
                raise ValueError("row_heights length must equal the number of rendered rows")
            return heights
        heights = [1.0] * self.rows
        if self.distribution_row:
            heights.append(0.35)
        return heights
