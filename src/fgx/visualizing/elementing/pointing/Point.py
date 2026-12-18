"""Single-point marker element."""

from __future__ import annotations

from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.pointing.PointParameter import PointParameter


class Point(DataPlotter):
    """Render a single ``(x, y)`` marker."""

    _param_class = PointParameter

    def __init__(
        self,
        x: float,
        y: float,
        params: PointParameter | None = None,
    ) -> None:
        """Store the marker coordinates and optional styling.

        Args:
            x: Marker x coordinate.
            y: Marker y coordinate.
            params: Optional default styling for this marker.
        """
        super().__init__(params)
        self.x = x
        self.y = y

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        canvas.ax().plot([self.x], [self.y], **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        go = require_plotly()
        effective = self._effective_params(params)
        canvas.fig().add_trace(
            go.Scatter(x=[self.x], y=[self.y], mode="markers", **effective.to_plotly())
        )
