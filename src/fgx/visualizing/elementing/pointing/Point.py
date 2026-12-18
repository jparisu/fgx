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
        """Draw the point with ``Axes.plot`` as a one-vertex line.

        Set a ``marker`` in the styling: a one-vertex line alone draws nothing.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`PointParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        canvas.ax().plot([self.x], [self.y], **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the point as one ``go.Scatter`` trace in ``markers`` mode.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`PointParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        canvas.fig().add_trace(
            go.Scatter(x=[self.x], y=[self.y], mode="markers", **effective.to_plotly())
        )
