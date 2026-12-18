"""Single-curve plotter from generic data or a 1-D HyperPlane."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from fgx.visualizing.elementing import DataPlotter, DataPlotterParameter, Line, LineParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas

if TYPE_CHECKING:
    from fgx.mathing.dataholding import HyperPlane


class LinePlot(DataPlotter):
    """Render a single curve from ``x, y`` data by composing an elementing ``Line``."""

    _param_class = LineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        params: LineParameter | None = None,
    ) -> None:
        """Store the curve coordinates and optional styling.

        Args:
            x: Curve x values.
            y: Curve y values.
            params: Optional default line styling.
        """
        super().__init__(params)
        self._line = Line(x, y)

    @classmethod
    def from_hyperplane(
        cls,
        hyperplane: HyperPlane,
        params: LineParameter | None = None,
    ) -> LinePlot:
        """Build a line from a one-dimensional :class:`HyperPlane`.

        Args:
            hyperplane: A 1-D hyperplane; its single axis is the x values and its
                stored values are the y values.
            params: Optional default line styling.

        Raises:
            ValueError: If the hyperplane is not one-dimensional.
        """
        if hyperplane.dim() != 1:
            raise ValueError("from_hyperplane requires a one-dimensional HyperPlane")
        grid = hyperplane.grid()
        x = grid[grid.keys()[0]]
        return cls(list(x), list(hyperplane._values), params)

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the curve with ``Axes.plot``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._line.render_matplotlib(canvas, self._effective_params(params))

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the curve as one ``go.Scatter`` trace in ``lines`` mode.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`LineParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._line.render_plotly(canvas, self._effective_params(params))
