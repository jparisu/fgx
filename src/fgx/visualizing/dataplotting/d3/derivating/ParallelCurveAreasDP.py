"""Derived 3D plotter for parallel curves with filled baseline areas."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import AreaParams
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import LineParams
from fgx.visualizing.dataplotting.d2.primitiving.ScatterDP import ScatterParams
from fgx.visualizing.dataplotting.d3.primitiving import Area_DP3, Line_DP3, Scatter_DP3
from fgx.visualizing.dataplotting.DataPlotter3D import DataPlotter3D, MatplotlibAxes3D, PlotlyAxes3D


@dataclass(frozen=True)
class _ThemeColor:
    """Color token compatible with both Matplotlib and Plotly conversion hooks."""

    value: str

    def to_matplotlib(self) -> str:
        return self.value

    def to_plotly(self) -> str:
        return self.value


class _MatplotlibThemeBridge:
    """Resolve theme names to Matplotlib colormaps and sample gradient colors."""

    _DEFAULT_THEME = "cool"
    _THEME_ALIASES: dict[str, str] = {
        # Backward-compatible aliases from previous ad-hoc palettes.
        "cool": "cool",
        "warm": "autumn",
        "gray": "Greys",
        "rainbow": "rainbow",
        "earth": "gist_earth",
    }

    @classmethod
    def sample_gradient(cls, *, theme: str, n: int) -> list[_ThemeColor]:
        if n <= 0:
            return []
        cmap = cls._resolve_colormap(theme)
        sample_points = np.asarray([0.5], dtype=float) if n == 1 else np.linspace(0.0, 1.0, num=n, dtype=float)
        return [_ThemeColor(mcolors.to_hex(cmap(float(point)), keep_alpha=False)) for point in sample_points]

    @classmethod
    def _resolve_colormap(cls, theme: str) -> Any:
        requested = cls._THEME_ALIASES.get(str(theme).strip(), str(theme).strip() or cls._DEFAULT_THEME)
        try:
            return mpl.colormaps.get_cmap(requested)
        except ValueError:
            fallback = cls._THEME_ALIASES.get(cls._DEFAULT_THEME, cls._DEFAULT_THEME)
            return mpl.colormaps.get_cmap(fallback)


class ParallelCurveAreas_DP3(DataPlotter3D):
    """Render one x-parallel 3D curve per feature value with area to z-baseline."""

    def __init__(
        self,
        *,
        x_values: NDArray[np.floating],
        y_axis: NDArray[np.floating],
        z_matrix: NDArray[np.floating],
        label: str,
        theme: str = "cool",
        azimuth: float = 45.0,
        elevation: float = 25.0,
        line_params: Mapping[str, Any] | None = None,
        area_params: Mapping[str, Any] | None = None,
        plane_line_xy: tuple[NDArray[np.floating], NDArray[np.floating]] | None = None,
        plane_scatter_xy: tuple[NDArray[np.floating], NDArray[np.floating]] | None = None,
        plane_line_params: Mapping[str, Any] | None = None,
        plane_scatter_params: Mapping[str, Any] | None = None,
        z_baseline: float = 0.0,
    ) -> None:
        self.x_values = as_1d(x_values).astype(float)
        self.y_axis = as_1d(y_axis).astype(float)
        self.z_matrix = np.asarray(z_matrix, dtype=float)
        if self.z_matrix.shape != (self.x_values.shape[0], self.y_axis.shape[0]):
            raise ValueError(
                "ParallelCurveAreas_DP3 expects z_matrix shape (n_curves, n_points) to match x_values/y_axis; "
                f"got {self.z_matrix.shape} for {self.x_values.shape[0]} and {self.y_axis.shape[0]}."
            )

        self.label = str(label)
        self.theme = theme
        self.azimuth = float(azimuth)
        self.elevation = float(elevation)
        self.z_baseline = float(z_baseline)

        self._line_params = dict(line_params or {})
        self._area_params = dict(area_params or {})
        self._plane_line_xy = plane_line_xy
        self._plane_scatter_xy = plane_scatter_xy
        self._plane_line_params = dict(plane_line_params or {})
        self._plane_scatter_params = dict(plane_scatter_params or {})

    def _matplotlib_plot(self, axis: MatplotlibAxes3D) -> None:
        areas, lines = self._build_curve_plotters()
        for area in areas:
            area._matplotlib_plot(axis)
        for line in lines:
            line._matplotlib_plot(axis)
        self._plot_plane_overlays_matplotlib(axis)
        axis.ax.view_init(elev=self.elevation, azim=self.azimuth)

    def _plotly_plot(self, axis: PlotlyAxes3D) -> None:
        areas, lines = self._build_curve_plotters()
        for area in areas:
            area._plotly_plot(axis)
        for line in lines:
            line._plotly_plot(axis)
        self._plot_plane_overlays_plotly(axis)
        axis.fig.update_layout(scene_camera=self._plotly_camera())

    def _build_curve_plotters(self) -> tuple[list[Area_DP3], list[Line_DP3]]:
        colors = _MatplotlibThemeBridge.sample_gradient(theme=self.theme, n=self.x_values.shape[0])
        areas: list[Area_DP3] = []
        lines: list[Line_DP3] = []

        for idx, x_value in enumerate(self.x_values):
            x_curve = np.full_like(self.y_axis, fill_value=float(x_value), dtype=float)
            z_curve = self.z_matrix[idx]

            area_dict = {
                "fill_alpha": 0.25,
                "linewidth": 0.0,
            }
            area_dict.update(self._area_params)
            area = Area_DP3(
                x=x_curve,
                y=self.y_axis,
                z=z_curve,
                params=AreaParams.from_dict(area_dict),
                baseline=self.z_baseline,
            )
            if area.params.color is None:
                area.params.color = colors[idx]  # type: ignore[assignment]
            if area.params.fillcolor is None:
                area.params.fillcolor = colors[idx]  # type: ignore[assignment]
            areas.append(area)

            line_dict = {
                "linewidth": 1.6,
                "alpha": 0.95,
                "label": self.label if idx == 0 and self._label_active else None,
            }
            line_dict.update(self._line_params)
            if idx > 0:
                line_dict["label"] = None
            line = Line_DP3(x=x_curve, y=self.y_axis, z=z_curve, params=LineParams.from_dict(line_dict))
            if line.params.color is None:
                line.params.color = colors[idx]  # type: ignore[assignment]
            lines.append(line)

        return areas, lines

    def _plot_plane_overlays_matplotlib(self, axis: MatplotlibAxes3D) -> None:
        if self._plane_line_xy is not None:
            x_line, y_line = self._plane_line_xy
            line_dict = {
                "color": "black",
                "linewidth": 2.0,
                "linestyle": "dashed",
                "label": "average prediction" if self._label_active else None,
            }
            line_dict.update(self._plane_line_params)
            line = Line_DP3(
                x=np.asarray(x_line, dtype=float),
                y=np.asarray(y_line, dtype=float),
                z=np.full_like(np.asarray(x_line, dtype=float), self.z_baseline),
                params=LineParams.from_dict(line_dict),
            )
            line._matplotlib_plot(axis)

        if self._plane_scatter_xy is not None:
            x_scatter, y_scatter = self._plane_scatter_xy
            scatter_dict = {
                "color": "black",
                "alpha": 0.45,
                "markersize": 4.0,
                "marker": "circle",
                "label": "real predictions" if self._label_active else None,
            }
            scatter_dict.update(self._plane_scatter_params)
            scatter = Scatter_DP3(
                x=np.asarray(x_scatter, dtype=float),
                y=np.asarray(y_scatter, dtype=float),
                z=np.full_like(np.asarray(x_scatter, dtype=float), self.z_baseline),
                params=ScatterParams.from_dict(scatter_dict),
            )
            scatter._matplotlib_plot(axis)

    def _plot_plane_overlays_plotly(self, axis: PlotlyAxes3D) -> None:
        if self._plane_line_xy is not None:
            x_line, y_line = self._plane_line_xy
            line_dict = {
                "color": "black",
                "linewidth": 3.0,
                "linestyle": "dashdot",
                "label": "average prediction" if self._label_active else None,
            }
            line_dict.update(self._plane_line_params)
            line = Line_DP3(
                x=np.asarray(x_line, dtype=float),
                y=np.asarray(y_line, dtype=float),
                z=np.full_like(np.asarray(x_line, dtype=float), self.z_baseline),
                params=LineParams.from_dict(line_dict),
            )
            line._plotly_plot(axis)

        if self._plane_scatter_xy is not None:
            x_scatter, y_scatter = self._plane_scatter_xy
            scatter_dict = {
                "color": "black",
                "alpha": 0.45,
                "markersize": 4.0,
                "marker": "circle",
                "label": "real predictions" if self._label_active else None,
            }
            scatter_dict.update(self._plane_scatter_params)
            scatter = Scatter_DP3(
                x=np.asarray(x_scatter, dtype=float),
                y=np.asarray(y_scatter, dtype=float),
                z=np.full_like(np.asarray(x_scatter, dtype=float), self.z_baseline),
                params=ScatterParams.from_dict(scatter_dict),
            )
            scatter._plotly_plot(axis)

    def _plotly_camera(self) -> dict[str, Any]:
        az = np.deg2rad(self.azimuth)
        el = np.deg2rad(self.elevation)
        radius = 1.8
        return {
            "eye": {
                "x": float(radius * np.cos(el) * np.cos(az)),
                "y": float(radius * np.cos(el) * np.sin(az)),
                "z": float(radius * np.sin(el)),
            }
        }
