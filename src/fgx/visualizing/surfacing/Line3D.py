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
        """Draw the 3D polyline with ``Axes3D.plot``.

        The canvas must hold a 3D axes, such as the one
        :class:`~fgx.visualizing.surfacing.SurfaceFigureBuilder` builds.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        canvas.ax().plot(self.x, self.y, self.z, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the polyline as one ``go.Scatter3d`` trace in ``lines`` mode.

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
        canvas.fig().add_trace(
            go.Scatter3d(x=self.x, y=self.y, z=self.z, mode="lines", **effective.to_plotly())
        )
