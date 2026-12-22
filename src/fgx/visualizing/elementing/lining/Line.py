"""Connected polyline element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.lining.LineParameter import LineParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel


class Line(DataPlotter):
    """Render a connected polyline through ``(x, y)`` coordinate arrays."""

    _param_class = LineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        params: LineParameter | None = None,
    ) -> None:
        """Store the polyline coordinates and optional styling.

        Args:
            x: Vertex x coordinates.
            y: Vertex y coordinates.
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        self.x = x
        self.y = y

    def render_matplotlib(
        self,
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the polyline with ``Axes.plot``.

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        panel.ax().plot(self.x, self.y, **effective.to_matplotlib())

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the polyline as one ``go.Scatter`` trace in ``lines`` mode.

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        panel.fig().add_trace(go.Scatter(x=self.x, y=self.y, mode="lines", **effective.to_plotly()))
