"""Point-cloud element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter


class Scatter(DataPlotter):
    """Render ``N`` points from parallel coordinate arrays."""

    _param_class = ScatterParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        params: ScatterParameter | None = None,
    ) -> None:
        """Store the point coordinates and optional styling.

        Args:
            x: Point x coordinates.
            y: Point y coordinates.
            params: Optional default styling for the cloud.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if params is not None:
            if params.sizes is not None and len(params.sizes) != len(x):
                raise ValueError("sizes must match the number of points")
            if params.colors is not None and len(params.colors) != len(x):
                raise ValueError("colors must match the number of points")
        self.x = x
        self.y = y

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the points with ``Axes.scatter``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`ScatterParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        canvas.ax().scatter(self.x, self.y, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the points as one ``go.Scatter`` trace in ``markers`` mode.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`ScatterParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        canvas.fig().add_trace(
            go.Scatter(x=self.x, y=self.y, mode="markers", **effective.to_plotly())
        )
