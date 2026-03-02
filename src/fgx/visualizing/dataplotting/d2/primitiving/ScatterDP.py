"""2D scatter plotter primitive and its style parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes
from fgx.visualizing.dataplotting.DataPlotterParams import Color, DataPlotterParams, ScatterSymbol


@dataclass
class ScatterParams(DataPlotterParams):
    """Configuration values for 2D scatter rendering.

    Attributes:
        color: Marker face color.
        edgecolor: Marker edge color.
        alpha: Global opacity.
        marker: Marker symbol.
        markersize: Marker size in points.
        linewidth: Marker edge line width.
        zorder: Drawing order (Matplotlib) / trace order hint (Plotly).
        label: Legend label.
    """

    color: Color | None = None
    edgecolor: Color | None = None
    alpha: float | None = None
    marker: ScatterSymbol | None = None
    markersize: float | None = None
    linewidth: float | None = None
    zorder: int | None = None
    label: str | None = None

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return accepted aliases for scatter parameter keys."""
        return {
            "opacity": "alpha",
            "size": "markersize",
        }


class Scatter_DP2(DataPlotter):
    """2D scatter plotter rendered in Matplotlib and Plotly.

    Args:
        x: 1D x-values.
        y: 1D y-values.
        params: ``ScatterParams`` instance or dict that can be converted to one.
    """

    def __init__(self, x: NDArray[np.floating], y: NDArray[np.floating], params: ScatterParams | dict[str, Any]):
        """Create a 2D scatter plotter from points and style parameters."""
        self.x = as_1d(x)
        self.y = as_1d(y)
        check_1d_xy(self.x, self.y, "Scatter_DP2")

        if isinstance(params, dict):
            self.params = ScatterParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this scatter to Matplotlib."""
        axis.ax.scatter(self.x, self.y, **self.mpl_scatter_kwargs(self.params, include_label=self._label_active))

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this scatter to Plotly."""
        axis.add_trace(
            go.Scatter(x=self.x, y=self.y, **self.plotly_scatter_kwargs(self.params, include_label=self._label_active))
        )

    @classmethod
    def mpl_scatter_kwargs(cls, params: ScatterParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``ScatterParams`` to Matplotlib ``scatter`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include ``label`` key when available.
        """
        kwargs: dict[str, Any] = {}
        if params.color is not None:
            kwargs["color"] = params.color.to_matplotlib()
        if params.edgecolor is not None:
            kwargs["edgecolors"] = params.edgecolor.to_matplotlib()
        if params.alpha is not None:
            kwargs["alpha"] = params.alpha
        if params.marker is not None:
            kwargs["marker"] = params.marker.to_matplotlib()
        if params.markersize is not None:
            # Matplotlib's scatter uses area units for marker size.
            kwargs["s"] = params.markersize**2
        if params.linewidth is not None:
            kwargs["linewidths"] = params.linewidth
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["label"] = params.label
        return kwargs

    @classmethod
    def plotly_scatter_kwargs(cls, params: ScatterParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``ScatterParams`` to Plotly ``go.Scatter`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include legend ``name`` when available.
        """
        kwargs: dict[str, Any] = {"mode": "markers"}

        marker_cfg: dict[str, Any] = {}
        if params.color is not None:
            marker_cfg["color"] = params.color.to_plotly()
        if params.marker is not None:
            marker_cfg["symbol"] = params.marker.to_plotly()
        if params.markersize is not None:
            marker_cfg["size"] = params.markersize
        if params.edgecolor is not None or params.linewidth is not None:
            marker_line: dict[str, Any] = {}
            if params.edgecolor is not None:
                marker_line["color"] = params.edgecolor.to_plotly()
            if params.linewidth is not None:
                marker_line["width"] = params.linewidth
            marker_cfg["line"] = marker_line
        if marker_cfg:
            kwargs["marker"] = marker_cfg

        if params.alpha is not None:
            kwargs["opacity"] = params.alpha
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["name"] = params.label

        return kwargs
