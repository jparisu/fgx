"""Disconnected multi-segment polyline element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining.LineParameter import LineParameter

_Segment = tuple[Sequence[float], Sequence[float]]


class SegmentedLine(DataPlotter):
    """Render several ``(x, y)`` polylines that share one style but stay disconnected.

    Unlike :class:`Line`, consecutive segments are never joined, so the element
    reads as separate pieces (e.g. one per bin) while keeping every point of each
    segment. All segments share a single :class:`LineParameter` styling.
    """

    _param_class = LineParameter

    def __init__(
        self,
        segments: Sequence[_Segment],
        params: LineParameter | None = None,
    ) -> None:
        """Store the segments and optional styling.

        Args:
            segments: One ``(x, y)`` coordinate pair per disconnected segment.
            params: Optional default styling shared by every segment.

        Raises:
            ValueError: If any segment's ``x`` and ``y`` differ in length.
        """
        super().__init__(params)
        self._segments: list[tuple[list[float], list[float]]] = []
        for x, y in segments:
            xs, ys = list(x), list(y)
            if len(xs) != len(ys):
                raise ValueError("each segment's x and y must have the same length")
            self._segments.append((xs, ys))

    def _joined(self) -> tuple[list[float], list[float]]:
        """Return all segments concatenated with NaN separators between them."""
        out_x: list[float] = []
        out_y: list[float] = []
        for index, (xs, ys) in enumerate(self._segments):
            if index:
                out_x.append(float("nan"))
                out_y.append(float("nan"))
            out_x.extend(xs)
            out_y.extend(ys)
        return out_x, out_y

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw every segment in one ``Axes.plot`` call, separated by NaN gaps.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        x, y = self._joined()
        canvas.ax().plot(x, y, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add every segment to one ``go.Scatter`` trace, separated by NaN gaps.

        ``connectgaps=False`` keeps the segments disconnected.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        x, y = self._joined()
        canvas.fig().add_trace(
            go.Scatter(x=x, y=y, mode="lines", connectgaps=False, **effective.to_plotly())
        )
