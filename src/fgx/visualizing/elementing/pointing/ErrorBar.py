"""Error-bar element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.pointing.ErrorBarParameter import ErrorBarParameter


class ErrorBar(DataPlotter):
    """Render ``N`` points with optional horizontal and/or vertical error bars."""

    _param_class = ErrorBarParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        xerr: Sequence[float] | float | None = None,
        yerr: Sequence[float] | float | None = None,
        params: ErrorBarParameter | None = None,
    ) -> None:
        """Store the coordinates, error magnitudes, and optional styling.

        Args:
            x: Point x coordinates.
            y: Point y coordinates.
            xerr: Horizontal error magnitudes; a scalar or one value per point.
            yerr: Vertical error magnitudes; a scalar or one value per point.
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length, or if an array
                ``xerr`` / ``yerr`` does not match the number of points.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if isinstance(xerr, Sequence) and len(xerr) != len(x):
            raise ValueError("xerr must match the number of points")
        if isinstance(yerr, Sequence) and len(yerr) != len(x):
            raise ValueError("yerr must match the number of points")
        self.x = x
        self.y = y
        self.xerr = xerr
        self.yerr = yerr

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the points and their error bars with ``Axes.errorbar``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`ErrorBarParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        canvas.ax().errorbar(
            self.x,
            self.y,
            xerr=self.xerr,
            yerr=self.yerr,
            **effective.to_matplotlib(),
        )

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the points as one marker ``go.Scatter`` trace with error bars.

        A scalar error becomes a ``constant`` plotly error bar and a sequence a
        per-point ``data`` one. Both ``error_x`` and ``error_y`` take the color,
        thickness and cap width of :meth:`ErrorBarParameter.plotly_error_style`.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`ErrorBarParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        trace_kwargs = effective.to_plotly()
        style = effective.plotly_error_style() if isinstance(effective, ErrorBarParameter) else {}
        if self.xerr is not None:
            trace_kwargs["error_x"] = {**self._plotly_error(self.xerr), **style}
        if self.yerr is not None:
            trace_kwargs["error_y"] = {**self._plotly_error(self.yerr), **style}
        canvas.fig().add_trace(go.Scatter(x=self.x, y=self.y, mode="markers", **trace_kwargs))

    @staticmethod
    def _plotly_error(err: Sequence[float] | float) -> dict[str, Any]:
        if isinstance(err, Sequence):
            return {"type": "data", "array": err, "visible": True}
        return {"type": "constant", "value": err, "visible": True}
