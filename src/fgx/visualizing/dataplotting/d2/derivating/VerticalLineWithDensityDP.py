"""Derived vertical-line profile with side density curve and filled area."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import Area_DP2, AreaParams
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class VerticalLineWithDensity_DP2(DataPlotter):
    """Vertical baseline line with side density curve and enclosed area.

    Args:
        x: Feature value where the vertical baseline is drawn.
        y: 1D y-axis support for the density (typically prediction values).
        density: Non-negative profile values over ``y``.
        width: Horizontal scaling applied to ``density``.
        side: Side where the curve is drawn: ``"right"`` or ``"left"``.
        line_params: Style for baseline vertical line.
        curve_params: Style for density curve. Uses ``line_params`` when omitted.
        area_params: Style for filled area between baseline and curve.
    """

    def __init__(
        self,
        *,
        x: float,
        y: NDArray[np.floating],
        density: NDArray[np.floating],
        width: float,
        side: Literal["right", "left"] = "right",
        line_params: LineParams | dict[str, Any],
        curve_params: LineParams | dict[str, Any] | None = None,
        area_params: AreaParams | dict[str, Any] | None = None,
    ) -> None:
        self.x = float(x)
        self.y = as_1d(y)
        self.density = as_1d(density)
        check_1d_xy(self.y, self.density, "VerticalLineWithDensity_DP2")

        if np.any(self.density < 0.0):
            raise ValueError("density values must be non-negative.")

        self.width = float(width)
        if self.width < 0.0:
            raise ValueError("width must be non-negative.")

        if side not in {"right", "left"}:
            raise ValueError(f"Unsupported side={side!r}. Use 'right' or 'left'.")
        self.side: Literal["right", "left"] = side

        if isinstance(line_params, dict):
            self.line_params = LineParams.from_dict(line_params)
        else:
            self.line_params = line_params.copy()

        if curve_params is None:
            self.curve_params = self.line_params.copy()
            self.curve_params.label = None
        elif isinstance(curve_params, dict):
            self.curve_params = LineParams.from_dict(curve_params)
        else:
            self.curve_params = curve_params.copy()

        if area_params is None:
            self.area_params = AreaParams.from_dict({})
        elif isinstance(area_params, dict):
            self.area_params = AreaParams.from_dict(area_params)
        else:
            self.area_params = area_params.copy()

        # Keep only one legend entry for this combined primitive.
        if self.area_params.label is None:
            self.area_params.label = self.line_params.label
        self.line_params.label = None
        self.curve_params.label = None

    def _curve_x(self) -> NDArray[np.floating]:
        sign = 1.0 if self.side == "right" else -1.0
        return self.x + sign * self.width * self.density

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        curve_x = self._curve_x()
        baseline_x = np.full_like(self.y, self.x, dtype=float)

        area_params = self.area_params.copy()
        if not self._label_active:
            area_params.label = None

        axis.ax.fill_betweenx(
            self.y,
            baseline_x,
            curve_x,
            **Area_DP2.mpl_fill_kwargs(area_params, include_label=True),
        )
        axis.ax.plot(
            baseline_x,
            self.y,
            **Line_DP2.mpl_line_kwargs(self.line_params, include_label=False),
        )
        axis.ax.plot(
            curve_x,
            self.y,
            **Line_DP2.mpl_line_kwargs(self.curve_params, include_label=False),
        )

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        curve_x = self._curve_x()
        baseline_x = np.full_like(self.y, self.x, dtype=float)

        area_params = self.area_params.copy()
        if not self._label_active:
            area_params.label = None

        axis.add_trace(
            go.Scatter(
                x=baseline_x,
                y=self.y,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )

        curve_kwargs = Line_DP2.plotly_line_kwargs(self.curve_params, include_label=False)
        curve_kwargs["fill"] = "tonextx"
        fill_color = Area_DP2._plotly_fillcolor(area_params)
        if fill_color is not None:
            curve_kwargs["fillcolor"] = fill_color
        if area_params.label is not None:
            curve_kwargs["name"] = area_params.label

        axis.add_trace(go.Scatter(x=curve_x, y=self.y, **curve_kwargs))

        baseline_kwargs = Line_DP2.plotly_line_kwargs(self.line_params, include_label=False)
        baseline_kwargs["showlegend"] = False
        axis.add_trace(go.Scatter(x=baseline_x, y=self.y, **baseline_kwargs))
