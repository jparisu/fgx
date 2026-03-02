"""2D area plotter primitive and its style parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes
from fgx.visualizing.dataplotting.DataPlotterParams import Color


@dataclass
class AreaParams(LineParams):
    """Configuration values for area rendering.

    Attributes:
        baseline: Scalar baseline for area filling.
        fillcolor: Fill color (defaults to ``color`` when omitted).
        fill_alpha: Fill opacity (defaults to ``alpha`` when omitted).
    """

    baseline: float = 0.0
    fillcolor: Color | None = None
    fill_alpha: float | None = None

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return accepted aliases for area parameter keys."""
        aliases = dict(LineParams.aliases())
        aliases.update(
            {
                "fill_opacity": "fill_alpha",
                "base": "baseline",
            }
        )
        return aliases


class Area_DP2(DataPlotter):
    """2D area plotter rendered in Matplotlib and Plotly.

    Args:
        x: 1D x-values.
        y: 1D y-values.
        params: ``AreaParams`` instance or dict that can be converted to one.
    """

    def __init__(self, x: NDArray[np.floating], y: NDArray[np.floating], params: AreaParams | dict[str, Any]):
        """Create a 2D area plotter from points and style parameters."""
        self.x = as_1d(x)
        self.y = as_1d(y)
        check_1d_xy(self.x, self.y, "Area_DP2")

        if isinstance(params, dict):
            self.params = AreaParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this area to Matplotlib."""
        axis.ax.fill_between(
            self.x,
            self.params.baseline,
            self.y,
            **self.mpl_fill_kwargs(self.params, include_label=self._label_active),
        )

        line_kwargs = Line_DP2.mpl_line_kwargs(self.params, include_label=False)
        if line_kwargs:
            axis.ax.plot(self.x, self.y, **line_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this area to Plotly."""
        baseline = float(self.params.baseline)
        area_kwargs = self.plotly_area_kwargs(self.params, include_label=self._label_active)

        if baseline == 0.0:
            axis.add_trace(go.Scatter(x=self.x, y=self.y, **area_kwargs, fill="tozeroy"))
            return

        baseline_trace = go.Scatter(
            x=self.x,
            y=np.full_like(self.x, baseline),
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
        axis.add_trace(baseline_trace)
        axis.add_trace(go.Scatter(x=self.x, y=self.y, **area_kwargs, fill="tonexty"))

    @classmethod
    def mpl_fill_kwargs(cls, params: AreaParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``AreaParams`` to Matplotlib ``fill_between`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include ``label`` key when available.
        """
        kwargs: dict[str, Any] = {}

        fill_color = params.fillcolor if params.fillcolor is not None else params.color
        if fill_color is not None:
            kwargs["color"] = fill_color.to_matplotlib()

        fill_alpha = params.fill_alpha if params.fill_alpha is not None else params.alpha
        if fill_alpha is not None:
            kwargs["alpha"] = fill_alpha

        if params.linewidth is not None:
            kwargs["linewidth"] = params.linewidth
        if params.linestyle is not None:
            kwargs["linestyle"] = params.linestyle.to_matplotlib()
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["label"] = params.label
        return kwargs

    @classmethod
    def plotly_area_kwargs(cls, params: AreaParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``AreaParams`` to Plotly ``go.Scatter`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include legend ``name`` when available.
        """
        kwargs = Line_DP2.plotly_line_kwargs(params, include_label=False)

        fill_color = cls._plotly_fillcolor(params)
        if fill_color is not None:
            kwargs["fillcolor"] = fill_color

        if include_label and params.label is not None:
            kwargs["name"] = params.label
        return kwargs

    @staticmethod
    def _plotly_fillcolor(params: AreaParams) -> str | None:
        """Resolve Plotly fill color including optional alpha override."""
        color = params.fillcolor if params.fillcolor is not None else params.color
        if color is None:
            return None

        if params.fill_alpha is None:
            return color.to_plotly()

        rgba = mcolors.to_rgba(color.to_plotly(), alpha=params.fill_alpha)
        return f"rgba({int(rgba[0] * 255)}, {int(rgba[1] * 255)}, {int(rgba[2] * 255)}, {rgba[3]:.4f})"
