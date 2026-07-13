"""Polyline element with per-segment opacity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from matplotlib.collections import LineCollection

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining.WeightedOpacityLineParameter import (
    WeightedOpacityLineParameter,
)

_DEFAULT_COLOR = Color((0.0, 0.0, 0.0, 1.0))


class WeightedOpacityLine(DataPlotter):
    """Render a polyline where each segment's opacity is set by a weight.

    Segment-level rendering for plotly builds one trace per segment and is
    expensive for large arrays.
    """

    _param_class = WeightedOpacityLineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        weights: Sequence[float],
        params: WeightedOpacityLineParameter | None = None,
    ) -> None:
        """Store the polyline coordinates, per-segment weights, and styling.

        Args:
            x: Vertex x coordinates.
            y: Vertex y coordinates.
            weights: Opacity in [0, 1] for each segment (``len(x) - 1`` values).
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length, or if ``weights``
                does not have ``len(x) - 1`` values.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(weights) != len(x) - 1:
            raise ValueError("weights must have length len(x) - 1")
        self.x = x
        self.y = y
        self.weights = weights

    def _segments(self) -> list[list[tuple[float, float]]]:
        return [
            [(self.x[i], self.y[i]), (self.x[i + 1], self.y[i + 1])] for i in range(len(self.x) - 1)
        ]

    def _base_color(self, effective: DataPlotterParameter) -> Color:
        if isinstance(effective, WeightedOpacityLineParameter) and effective.color is not None:
            return effective.color
        return _DEFAULT_COLOR

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        r, g, b, _ = self._base_color(effective).to_rgba()
        colors = [(r, g, b, float(w)) for w in self.weights]
        kwargs: dict[str, Any] = {"colors": colors}
        if isinstance(effective, WeightedOpacityLineParameter) and effective.linewidth is not None:
            kwargs["linewidths"] = effective.linewidth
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
        color = effective._color_to_plotly(self._base_color(effective))
        linewidth = None
        if isinstance(effective, WeightedOpacityLineParameter):
            linewidth = effective.linewidth
        fig = canvas.fig()
        for i in range(len(self.x) - 1):
            line: dict[str, Any] = {"color": color}
            if linewidth is not None:
                line["width"] = linewidth
            fig.add_trace(
                go.Scatter(
                    x=[self.x[i], self.x[i + 1]],
                    y=[self.y[i], self.y[i + 1]],
                    mode="lines",
                    line=line,
                    opacity=float(self.weights[i]),
                    showlegend=False,
                )
            )
