"""2D line plotter primitive and its style parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes
from fgx.visualizing.dataplotting.DataPlotterParams import Color, DataPlotterParams, LineStyle, ScatterSymbol


@dataclass
class LineParams(DataPlotterParams):
    """Configuration values for 2D line rendering.

    Attributes:
        color: Line (and marker) color.
        alpha: Global opacity.
        linewidth: Line width.
        linestyle: Line dash style.
        marker: Point marker symbol.
        markersize: Marker size.
        zorder: Drawing order (Matplotlib) / trace order hint (Plotly).
        label: Legend label.
    """

    color: Color | None = None
    alpha: float | None = None
    linewidth: float | None = None
    linestyle: LineStyle | None = None
    marker: ScatterSymbol | None = None
    markersize: float | None = None
    zorder: int | None = None
    label: str | None = None

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return accepted aliases for line parameter keys.

        Returns:
            Mapping from alternate external keys to canonical fields.
        """
        return {
            "opacity": "alpha",
            "style": "linestyle",
        }


class Line_DP2(DataPlotter):
    """2D line plotter rendered in Matplotlib and Plotly.

    Args:
        x: 1D x-values.
        y: 1D y-values.
        params: ``LineParams`` instance or dict that can be converted to one.
    """

    def __init__(self, x: NDArray[np.floating], y: NDArray[np.floating], params: LineParams | dict[str, Any]):
        """Create a 2D line plotter from points and style parameters."""
        self.x = as_1d(x)
        self.y = as_1d(y)
        check_1d_xy(self.x, self.y, "Line_DP2")

        if isinstance(params, dict):
            self.params = LineParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this line to Matplotlib.

        Args:
            axis: Target Matplotlib axis wrapper.
        """
        axis.ax.plot(self.x, self.y, **self.mpl_line_kwargs(self.params, include_label=self._label_active))

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this line to Plotly.

        Args:
            axis: Target Plotly axis wrapper.
        """
        axis.add_trace(
            go.Scatter(
                x=self.x,
                y=self.y,
                **self.plotly_line_kwargs(self.params, include_label=self._label_active),
            )
        )

    @classmethod
    def mpl_line_kwargs(cls, params: LineParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``LineParams`` to Matplotlib ``plot`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include ``label`` key when available.

        Returns:
            Matplotlib-compatible keyword arguments.
        """
        kwargs: dict[str, Any] = {}
        if params.color is not None:
            kwargs["color"] = params.color.to_matplotlib()
        if params.alpha is not None:
            kwargs["alpha"] = params.alpha
        if params.linewidth is not None:
            kwargs["linewidth"] = params.linewidth
        if params.linestyle is not None:
            kwargs["linestyle"] = params.linestyle.to_matplotlib()
        if params.marker is not None:
            kwargs["marker"] = params.marker.to_matplotlib()
        if params.markersize is not None:
            kwargs["markersize"] = params.markersize
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["label"] = params.label
        return kwargs

    @classmethod
    def plotly_line_kwargs(cls, params: LineParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``LineParams`` to Plotly ``go.Scatter`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include legend ``name`` when available.

        Returns:
            Plotly-compatible keyword arguments.
        """
        kwargs: dict[str, Any] = {"mode": "lines+markers" if params.marker is not None else "lines"}

        line_cfg: dict[str, Any] = {}
        if params.color is not None:
            line_cfg["color"] = params.color.to_plotly()
        if params.linewidth is not None:
            line_cfg["width"] = params.linewidth
        if params.linestyle is not None:
            line_cfg["dash"] = params.linestyle.to_plotly()
        if line_cfg:
            kwargs["line"] = line_cfg

        if params.marker is not None:
            marker_cfg: dict[str, Any] = {"symbol": params.marker.to_plotly()}
            if params.markersize is not None:
                marker_cfg["size"] = params.markersize
            if params.color is not None:
                marker_cfg["color"] = params.color.to_plotly()
            kwargs["marker"] = marker_cfg

        if params.alpha is not None:
            kwargs["opacity"] = params.alpha
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["name"] = params.label

        return kwargs
