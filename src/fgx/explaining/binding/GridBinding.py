"""Pair a row and column dimension into a coordinate resolver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fgx.explaining.binding.PlotDimension import PlotDimension

_ALL_KINDS = ("technique", "feature", "dataset")


@dataclass(frozen=True)
class Coordinate:
    """A resolved cell coordinate."""

    technique: Any
    feature: Any
    dataset: Any


class GridBinding:
    """Bind a row and a column dimension, fixing the remaining coordinate kind.

    Enforces the "exactly two varying dimensions" policy: the row and column
    dimensions must be of different kinds, and the third kind must be supplied as
    a single fixed value.
    """

    def __init__(
        self,
        row: PlotDimension,
        col: PlotDimension,
        fixed: dict[str, Any],
    ) -> None:
        """Build the binding.

        Args:
            row: Dimension mapped to grid rows.
            col: Dimension mapped to grid columns.
            fixed: Single values for the coordinate kinds not covered by row/col.

        Raises:
            ValueError: If row and column share a kind, or a required fixed
                value is missing.
        """
        if row.kind() == col.kind():
            raise ValueError("row and column dimensions must be of different kinds")
        remaining = [kind for kind in _ALL_KINDS if kind not in (row.kind(), col.kind())]
        for kind in remaining:
            if kind not in fixed:
                raise ValueError(f"a fixed value for {kind!r} is required")
        self._row = row
        self._col = col
        self._fixed = dict(fixed)

    def rows(self) -> int:
        """Return the number of rows."""
        return self._row.size()

    def cols(self) -> int:
        """Return the number of columns."""
        return self._col.size()

    def coordinate(self, row_index: int, col_index: int) -> Coordinate:
        """Return the full coordinate for the cell at ``(row_index, col_index)``."""
        values = dict(self._fixed)
        values[self._row.kind()] = self._row.entries()[row_index]
        values[self._col.kind()] = self._col.entries()[col_index]
        return Coordinate(
            technique=values["technique"],
            feature=values["feature"],
            dataset=values["dataset"],
        )

    def row_labels(self) -> list[str]:
        """Return the row display labels."""
        return [self._row.label(index) for index in range(self._row.size())]

    def col_labels(self) -> list[str]:
        """Return the column display labels."""
        return [self._col.label(index) for index in range(self._col.size())]
