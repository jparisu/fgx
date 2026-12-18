"""Point-cloud element in three dimensions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter


class Scatter3D(DataPlotter):
    """Render ``N`` points from parallel ``(x, y, z)`` coordinate arrays."""

    _param_class = ScatterParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        z: Sequence[float],
        params: ScatterParameter | None = None,
    ) -> None:
        """Store the point coordinates and optional styling.

        Args:
            x: Point x coordinates.
            y: Point y coordinates.
            z: Point z coordinates.
            params: Optional default styling for the cloud.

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
        canvas.ax().scatter(self.x, self.y, self.z, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        go = require_plotly()
        effective = self._effective_params(params)
        canvas.fig().add_trace(
            go.Scatter3d(x=self.x, y=self.y, z=self.z, mode="markers", **effective.to_plotly())
        )
