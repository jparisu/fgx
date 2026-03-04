"""3D scatter plotter primitive."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.ScatterDP import ScatterParams
from fgx.visualizing.dataplotting.DataPlotter3D import DataPlotter3D, MatplotlibAxes3D, PlotlyAxes3D


class Scatter_DP3(DataPlotter3D):
    """3D scatter primitive."""

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        z: NDArray[np.floating],
        params: ScatterParams | dict[str, Any],
    ) -> None:
        self.x = as_1d(x)
        self.y = as_1d(y)
        self.z = as_1d(z)
        if not (self.x.shape == self.y.shape == self.z.shape):
            raise ValueError(
                "Scatter_DP3 expects x, y and z to share the same shape; "
                f"got {self.x.shape}, {self.y.shape}, {self.z.shape}."
            )

        if isinstance(params, dict):
            self.params = ScatterParams.from_dict(params)
        else:
            self.params = params.copy()

    def _matplotlib_plot(self, axis: MatplotlibAxes3D) -> None:
        axis.ax.scatter(self.x, self.y, self.z, **self._mpl_kwargs(include_label=self._label_active))

    def _plotly_plot(self, axis: PlotlyAxes3D) -> None:
        axis.add_trace(
            go.Scatter3d(
                x=self.x,
                y=self.y,
                z=self.z,
                **self._plotly_kwargs(include_label=self._label_active),
            )
        )

    def _mpl_kwargs(self, include_label: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.params.color is not None:
            kwargs["color"] = self.params.color.to_matplotlib()
        if self.params.edgecolor is not None:
            kwargs["edgecolors"] = self.params.edgecolor.to_matplotlib()
        if self.params.alpha is not None:
            kwargs["alpha"] = self.params.alpha
        if self.params.marker is not None:
            kwargs["marker"] = self.params.marker.to_matplotlib()
        if self.params.markersize is not None:
            kwargs["s"] = self.params.markersize**2
        if self.params.linewidth is not None:
            kwargs["linewidths"] = self.params.linewidth
        if include_label and self.params.label is not None:
            kwargs["label"] = self.params.label
        return kwargs

    def _plotly_kwargs(self, include_label: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"mode": "markers"}

        marker_cfg: dict[str, Any] = {}
        if self.params.color is not None:
            marker_cfg["color"] = self.params.color.to_plotly()
        if self.params.marker is not None:
            marker_cfg["symbol"] = self.params.marker.to_plotly()
        if self.params.markersize is not None:
            marker_cfg["size"] = self.params.markersize
        if self.params.edgecolor is not None or self.params.linewidth is not None:
            marker_line: dict[str, Any] = {}
            if self.params.edgecolor is not None:
                marker_line["color"] = self.params.edgecolor.to_plotly()
            if self.params.linewidth is not None:
                marker_line["width"] = self.params.linewidth
            marker_cfg["line"] = marker_line
        if marker_cfg:
            kwargs["marker"] = marker_cfg

        if self.params.alpha is not None:
            kwargs["opacity"] = self.params.alpha
        if include_label and self.params.label is not None:
            kwargs["name"] = self.params.label

        return kwargs
