"""3D curtain-area plotter primitive."""

from __future__ import annotations

from typing import Any

import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import AreaParams
from fgx.visualizing.dataplotting.DataPlotter3D import DataPlotter3D, MatplotlibAxes3D, PlotlyAxes3D


class Area_DP3(DataPlotter3D):
    """3D area (curtain) between a polyline and a z-baseline plane."""

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        z: NDArray[np.floating],
        params: AreaParams | dict[str, Any],
        *,
        baseline: float = 0.0,
    ) -> None:
        self.x = as_1d(x)
        self.y = as_1d(y)
        self.z = as_1d(z)
        if not (self.x.shape == self.y.shape == self.z.shape):
            raise ValueError(
                "Area_DP3 expects x, y and z to share the same shape; "
                f"got {self.x.shape}, {self.y.shape}, {self.z.shape}."
            )

        if isinstance(params, dict):
            self.params = AreaParams.from_dict(params)
        else:
            self.params = params.copy()
        self.baseline = float(baseline)

    def _matplotlib_plot(self, axis: MatplotlibAxes3D) -> None:
        x_surface, y_surface, z_surface = self._surface_arrays()
        kwargs: dict[str, Any] = {}
        fill_color = self.params.fillcolor if self.params.fillcolor is not None else self.params.color
        if fill_color is not None:
            kwargs["color"] = fill_color.to_matplotlib()
        alpha = self.params.fill_alpha if self.params.fill_alpha is not None else self.params.alpha
        if alpha is not None:
            kwargs["alpha"] = alpha
        axis.ax.plot_surface(
            x_surface,
            y_surface,
            z_surface,
            shade=False,
            linewidth=0.0,
            antialiased=False,
            **kwargs,
        )

    def _plotly_plot(self, axis: PlotlyAxes3D) -> None:
        x_surface, y_surface, z_surface = self._surface_arrays()
        color = self._resolve_plotly_color()
        opacity = self.params.fill_alpha if self.params.fill_alpha is not None else self.params.alpha
        if opacity is None:
            opacity = 0.3

        trace_kwargs: dict[str, Any] = {
            "x": x_surface,
            "y": y_surface,
            "z": z_surface,
            "showscale": False,
            "opacity": opacity,
            "surfacecolor": np.ones_like(z_surface, dtype=float),
            "colorscale": [[0.0, color], [1.0, color]],
        }
        if self._label_active and self.params.label is not None:
            trace_kwargs["name"] = self.params.label
        else:
            trace_kwargs["showlegend"] = False
        axis.add_trace(go.Surface(**trace_kwargs))

    def _surface_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        baseline_row = np.full_like(self.z, self.baseline, dtype=float)
        x_surface = np.vstack((self.x, self.x))
        y_surface = np.vstack((self.y, self.y))
        z_surface = np.vstack((baseline_row, self.z))
        return x_surface, y_surface, z_surface

    def _resolve_plotly_color(self) -> str:
        fill_color = self.params.fillcolor if self.params.fillcolor is not None else self.params.color
        if fill_color is None:
            return "blue"
        return fill_color.to_plotly()

    @staticmethod
    def to_rgba(color: str, alpha: float) -> str:
        rgba = mcolors.to_rgba(color, alpha=alpha)
        return f"rgba({int(rgba[0] * 255)}, {int(rgba[1] * 255)}, {int(rgba[2] * 255)}, {rgba[3]:.4f})"
