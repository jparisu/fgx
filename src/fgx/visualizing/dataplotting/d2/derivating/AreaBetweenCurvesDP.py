"""Derived 2D area plotter filling between lower and upper curves."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import Area_DP2, AreaParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class AreaBetweenCurves_DP2(DataPlotter):
    """Fill area between two y-curves over the same x-axis."""

    def __init__(
        self,
        x: NDArray[np.floating],
        y_lower: NDArray[np.floating],
        y_upper: NDArray[np.floating],
        params: AreaParams | dict[str, Any],
    ) -> None:
        self.x = as_1d(x).astype(float, copy=False)
        lower = as_1d(y_lower).astype(float, copy=False)
        upper = as_1d(y_upper).astype(float, copy=False)
        check_1d_xy(self.x, lower, "AreaBetweenCurves_DP2")
        check_1d_xy(self.x, upper, "AreaBetweenCurves_DP2")

        # Accept any input order and normalize into lower/upper envelopes.
        self.y_lower = np.minimum(lower, upper)
        self.y_upper = np.maximum(lower, upper)

        if isinstance(params, dict):
            self.params = AreaParams.from_dict(params)
        else:
            self.params = params.copy()

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        axis.ax.fill_between(
            self.x,
            self.y_lower,
            self.y_upper,
            **Area_DP2.mpl_fill_kwargs(self.params, include_label=self._label_active),
        )

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        axis.add_trace(
            go.Scatter(
                x=self.x,
                y=self.y_lower,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        kwargs = Area_DP2.plotly_area_kwargs(self.params, include_label=self._label_active)
        kwargs["fill"] = "tonexty"
        # This primitive fills the area only; boundaries are handled by callers when needed.
        line_cfg = dict(kwargs.get("line", {}))
        line_cfg["width"] = 0
        kwargs["line"] = line_cfg
        kwargs["mode"] = "lines"
        axis.add_trace(go.Scatter(x=self.x, y=self.y_upper, **kwargs))
