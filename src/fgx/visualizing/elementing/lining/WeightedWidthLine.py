"""Polyline element with per-segment widths."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from matplotlib.collections import LineCollection

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining.WeightedWidthLineParameter import (
    WeightedWidthLineParameter,
)


class WeightedWidthLine(DataPlotter):
    """Render a polyline where each segment has an independent absolute width.

    Segment-level rendering for plotly builds one trace per segment and is
    expensive for large arrays.
    """

    _param_class = WeightedWidthLineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        widths: Sequence[float],
        params: WeightedWidthLineParameter | None = None,
    ) -> None:
        """Store the polyline coordinates, per-segment widths, and styling.

        Args:
            x: Vertex x coordinates.
            y: Vertex y coordinates.
            widths: Absolute line width for each segment (``len(x) - 1`` values).
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length, or if ``widths``
                does not have ``len(x) - 1`` values.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(widths) != len(x) - 1:
            raise ValueError("widths must have length len(x) - 1")
        self.x = x
        self.y = y
        self.widths = widths

    def _segments(self) -> list[list[tuple[float, float]]]:
        return [
            [(self.x[i], self.y[i]), (self.x[i + 1], self.y[i + 1])] for i in range(len(self.x) - 1)
        ]

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        kwargs: dict[str, Any] = {"linewidths": list(self.widths)}
        if isinstance(effective, WeightedWidthLineParameter):
            if effective.color is not None:
                kwargs["colors"] = [effective._color_to_matplotlib(effective.color)]
            if effective.alpha is not None:
                kwargs["alpha"] = effective.alpha
        collection = LineCollection(self._segments(), **kwargs)
        ax = canvas.ax()
        ax.add_collection(collection)
        ax.autoscale_view()

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        color = None
        opacity = None
        if isinstance(effective, WeightedWidthLineParameter):
            if effective.color is not None:
                color = effective._color_to_plotly(effective.color)
            opacity = effective.alpha
        fig = canvas.fig()
        for i in range(len(self.x) - 1):
            line: dict[str, Any] = {"width": self.widths[i]}
            if color is not None:
                line["color"] = color
            trace_kwargs: dict[str, Any] = {"line": line, "showlegend": False}
            if opacity is not None:
                trace_kwargs["opacity"] = opacity
            fig.add_trace(
                go.Scatter(
                    x=[self.x[i], self.x[i + 1]],
                    y=[self.y[i], self.y[i + 1]],
                    mode="lines",
                    **trace_kwargs,
                )
            )
