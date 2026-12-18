"""Multiple-curve plotter over a shared x axis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import DataPlotter, DataPlotterParameter, Line, LineParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class MultiLinePlot(DataPlotter):
    """Render several curves over a shared x axis, one elementing ``Line`` each."""

    _param_class = LineParameter

    def __init__(
        self,
        series: Sequence[Sequence[float]],
        x: Sequence[float] | None = None,
        colors: Sequence[Color] | None = None,
        params: LineParameter | None = None,
    ) -> None:
        """Store the series and optional styling.

        Args:
            series: One inner sequence per curve; all share the same length.
            x: Shared x values; defaults to ``0..len-1`` when omitted.
            colors: Optional per-curve colors; sampled from a palette otherwise.
            params: Optional base line styling shared by every curve.

        Raises:
            ValueError: If ``series`` is empty, curves differ in length, or
                ``colors`` length does not match the number of curves.
        """
        super().__init__(params)
        matrix = [list(row) for row in series]
        if not matrix:
            raise ValueError("series must not be empty")
        length = len(matrix[0])
        if any(len(row) != length for row in matrix):
            raise ValueError("all series must have the same length")
        if colors is not None and len(colors) != len(matrix):
            raise ValueError("colors length must equal the number of series")
        self._series = matrix
        self._x = list(x) if x is not None else list(range(length))
        self._colors = list(colors) if colors is not None else None

    def _line_params(self, index: int, base: LineParameter) -> LineParameter:
        color = self._colors[index] if self._colors is not None else self._palette(index)
        resolved = base.color if base.color is not None else color
        return LineParameter(
            color=resolved,
            linewidth=base.linewidth,
            linestyle=base.linestyle,
            alpha=base.alpha,
        )

    def _palette(self, index: int) -> Color:
        count = len(self._series)
        return Color.from_palette("viridis", index, max(count, 2))

    def _base(self, params: DataPlotterParameter | dict[str, Any] | None) -> LineParameter:
        effective = self._effective_params(params)
        assert isinstance(effective, LineParameter)
        return effective

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw one line per series with ``Axes.plot``.

        A curve takes the styling ``color`` when set, else its entry of
        ``colors``, else a viridis palette color; width, style and opacity
        are shared by every curve.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        base = self._base(params)
        for index, row in enumerate(self._series):
            Line(self._x, row).render_matplotlib(canvas, self._line_params(index, base))

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add one ``go.Scatter`` lines trace per series.

        A curve takes the styling ``color`` when set, else its entry of
        ``colors``, else a viridis palette color; width, style and opacity
        are shared by every curve.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        base = self._base(params)
        for index, row in enumerate(self._series):
            Line(self._x, row).render_plotly(canvas, self._line_params(index, base))

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        x: Sequence[float] | None = None,
        colors: Sequence[Color] | None = None,
        params: LineParameter | None = None,
    ) -> MultiLinePlot:
        """Build from a 2-D array where each row is one curve."""
        rows = np.asarray(matrix, dtype=float)
        if rows.ndim != 2:
            raise ValueError("matrix must be two-dimensional")
        return cls([list(row) for row in rows], x=x, colors=colors, params=params)
