"""Connected polyline element in three dimensions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining.LineParameter import LineParameter


class Line3D(DataPlotter):
    """Render a connected polyline through ``(x, y, z)`` coordinate arrays."""

    _param_class = LineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        z: Sequence[float],
        params: LineParameter | None = None,
    ) -> None:
        """Store the polyline coordinates and optional styling.

        Args:
            x: Vertex x coordinates.
            y: Vertex y coordinates.
            z: Vertex z coordinates.
            params: Optional default styling.

        Raises:
            ValueError: If ``x``, ``y`` and ``z`` do not all share one length.
        """
        super().__init__(params)
        if not (len(x) == len(y) == len(z)):
            raise ValueError("x, y and z must have the same length")
        self.x = x
        self.y = y
        self.z = z

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        canvas.ax().plot(self.x, self.y, self.z, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        go = require_plotly()
        effective = self._effective_params(params)
        canvas.fig().add_trace(
            go.Scatter3d(x=self.x, y=self.y, z=self.z, mode="lines", **effective.to_plotly())
        )
