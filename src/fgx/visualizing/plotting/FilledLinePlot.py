"""Line plotter with the area under the curve shaded to a baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    AreaParameter,
    AreaUnderCurve,
    DataPlotter,
    DataPlotterParameter,
    Line,
    LineParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class FilledLinePlot(DataPlotter):
    """Render a curve as a line with the area under it shaded to a baseline.

    Composes an :class:`AreaUnderCurve` (drawn first, underneath) with a
    :class:`Line` (drawn on top). The fill defaults to the line color at a
    reduced ``fill_alpha``, so the shaded region reads as a lighter wash beneath
    the line; pass ``fill_color`` to shade in a different color.
    """

    _param_class = LineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        baseline: float = 0.0,
        fill_alpha: float = 0.2,
        fill_color: Color | None = None,
        params: LineParameter | None = None,
    ) -> None:
        """Store the curve, baseline, and fill styling.

        Args:
            x: Curve x values.
            y: Curve y values.
            baseline: Constant lower boundary of the shaded area (default ``0``).
            fill_alpha: Opacity of the shaded area in [0, 1].
            fill_color: Fill color; defaults to the line color when omitted.
            params: Optional line styling (color, linewidth, ...).
        """
        super().__init__(params)
        self._x = list(x)
        self._y = list(y)
        self._baseline = baseline
        self._fill_alpha = fill_alpha
        self._fill_color = fill_color

    def _area_params(self, line: LineParameter) -> AreaParameter:
        color = self._fill_color if self._fill_color is not None else line.color
        return AreaParameter(color=color, alpha=self._fill_alpha)

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Shade the area under the curve down to ``baseline``, then draw the line.

        The fill uses ``fill_color`` (default: the line color) at ``fill_alpha``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site line styling (a :class:`LineParameter`
                or a dict of its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        line = self._effective_params(params)
        assert isinstance(line, LineParameter)
        AreaUnderCurve(self._x, self._y, self._baseline, self._area_params(line)).render_matplotlib(
            canvas
        )
        Line(self._x, self._y).render_matplotlib(canvas, line)

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Shade the area under the curve down to ``baseline``, then add the line.

        The fill uses ``fill_color`` (default: the line color) at ``fill_alpha``.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site line styling (a :class:`LineParameter`
                or a dict of its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        line = self._effective_params(params)
        assert isinstance(line, LineParameter)
        AreaUnderCurve(self._x, self._y, self._baseline, self._area_params(line)).render_plotly(
            canvas
        )
        Line(self._x, self._y).render_plotly(canvas, line)
