"""Filled-area element between two curves."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class Area(DataPlotter):
    """Render a filled region between two y-value arrays over a shared x axis."""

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
        effective = self._effective_params(params)
        canvas.ax().fill_between(self.x, self.y1, self.y2, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        fillcolor = None
        edge_line: dict[str, Any] = {}
        if isinstance(effective, AreaParameter):
            color = effective.color
            if color is not None:
                if effective.alpha is not None:
                    color = color.set_opacity(effective.alpha)
                fillcolor = effective._color_to_plotly(color)
            edge_line = effective.plotly_edge_line()
        fig = canvas.fig()
        fig.add_trace(
            go.Scatter(
                x=list(self.x),
                y=list(self.y2),
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        upper_kwargs: dict[str, Any] = {"fill": "tonexty", "showlegend": False}
        if fillcolor is not None:
            upper_kwargs["fillcolor"] = fillcolor
        if edge_line:
            upper_kwargs["line"] = edge_line
        else:
            upper_kwargs["line"] = {"width": 0}
        fig.add_trace(go.Scatter(x=list(self.x), y=list(self.y1), mode="lines", **upper_kwargs))
