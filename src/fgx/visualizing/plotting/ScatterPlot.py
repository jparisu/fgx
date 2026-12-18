"""Scatter plotter from generic data or two 1-D HyperPlanes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from fgx.visualizing.elementing import (
    DataPlotter,
    DataPlotterParameter,
    Scatter,
    ScatterParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas

if TYPE_CHECKING:
    from fgx.mathing.dataholding import HyperPlane


class ScatterPlot(DataPlotter):
    """Render a point cloud from ``x, y`` data by composing an elementing ``Scatter``."""

    _param_class = ScatterParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        params: ScatterParameter | None = None,
    ) -> None:
        """Store the point coordinates and optional styling.

        Args:
            x: Point x values.
            y: Point y values.
            params: Optional default scatter styling.
        """
        super().__init__(params)
        self._scatter = Scatter(x, y, params)

    @classmethod
    def from_hyperplanes(
        cls,
        x: HyperPlane,
        y: HyperPlane,
        params: ScatterParameter | None = None,
    ) -> ScatterPlot:
        """Build from two one-dimensional :class:`HyperPlane`s.

        Raises:
            ValueError: If either hyperplane is not one-dimensional.
        """
        if x.dim() != 1 or y.dim() != 1:
            raise ValueError("from_hyperplanes requires one-dimensional HyperPlanes")
        return cls(list(x._values), list(y._values), params)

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
        self._scatter.render_matplotlib(canvas, self._effective_params(params))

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
        self._scatter.render_plotly(canvas, self._effective_params(params))
