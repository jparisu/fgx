"""Point-cloud element in three dimensions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel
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
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the points with ``Axes3D.scatter``.

        The panel must hold a 3D axes, such as the one
        :class:`~fgx.visualizing._surfacing.SurfaceFigureBuilder` builds.

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling (a :class:`ScatterParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        panel.ax().scatter(self.x, self.y, self.z, **effective.to_matplotlib())

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the points as one ``go.Scatter3d`` trace in ``markers`` mode.

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling (a :class:`ScatterParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        panel.fig().add_trace(
            go.Scatter3d(x=self.x, y=self.y, z=self.z, mode="markers", **effective.to_plotly())
        )
