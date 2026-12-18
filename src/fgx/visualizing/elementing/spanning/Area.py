"""Filled-area element between two curves."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning._shared import band_polygons
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class Area(DataPlotter):
    """Render a filled region between two y-value arrays over a shared x axis.

    A position where ``x``, ``y1`` or ``y2`` is not finite (e.g. NaN) is left
    unfilled, splitting the area into separate pieces (a gap), on both backends.
    On plotly the area is one ``fill="toself"`` trace whose pieces are
    separated by gaps.
    """

    _param_class = AreaParameter

    def __init__(
        self,
        x: Sequence[float],
        y1: Sequence[float],
        y2: Sequence[float],
        params: AreaParameter | None = None,
    ) -> None:
        """Store the boundary curves and optional styling.

        Args:
            x: Shared x coordinates.
            y1: First boundary curve.
            y2: Second boundary curve.
            params: Optional default styling.

        Raises:
            ValueError: If ``x``, ``y1`` and ``y2`` do not all share one length.
        """
        super().__init__(params)
        if not (len(x) == len(y1) == len(y2)):
            raise ValueError("x, y1 and y2 must have the same length")
        self.x = x
        self.y1 = y1
        self.y2 = y2

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Fill between the curves with ``Axes.fill_between`` (NaN leaves a gap).

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling overriding the stored params.
        """
        effective = self._effective_params(params)
        canvas.ax().fill_between(self.x, self.y1, self.y2, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Fill between the curves with one ``fill="toself"`` trace.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        xs, ys = band_polygons(
            as_float_array(self.x), as_float_array(self.y2), as_float_array(self.y1)
        )
        if xs.size == 0:
            return
        trace_kwargs: dict[str, Any] = {
            "fill": "toself",
            "mode": "lines",
            "connectgaps": False,
            "showlegend": False,
            "line": {"width": 0},
        }
        if isinstance(effective, AreaParameter):
            color = effective.color
            if color is not None:
                if effective.alpha is not None:
                    color = color.set_opacity(effective.alpha)
                trace_kwargs["fillcolor"] = effective._color_to_plotly(color)
            edge_line = effective.plotly_edge_line()
            if edge_line:
                trace_kwargs["line"] = edge_line
        canvas.fig().add_trace(go.Scatter(x=xs, y=ys, **trace_kwargs))
