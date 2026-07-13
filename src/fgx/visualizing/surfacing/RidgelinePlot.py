"""Composite 3D ridgeline: parallel palette-colored areas with ground layers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining.LineParameter import LineParameter
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter
from fgx.visualizing.surfacing.Line3D import Line3D
from fgx.visualizing.surfacing.RidgeArea import RidgeArea
from fgx.visualizing.surfacing.Scatter3D import Scatter3D

_DEFAULT_AREA_ALPHA = 0.6
_DEFAULT_OUTLINE_WIDTH = 1.5
_DEFAULT_SCATTER = ScatterParameter(color=Color.from_name("grey"), size=12.0, alpha=0.35)
_DEFAULT_GROUND_LINE = LineParameter(
    color=Color.from_name("darkgreen"), linewidth=2.0, linestyle="--"
)


class RidgelinePlot(DataPlotter):
    """Draw a row of parallel filled areas plus optional ground scatter and line.

    Each position gets one :class:`RidgeArea` filled with a palette color and a
    matching top-outline :class:`Line3D`. An optional ground scatter and an
    optional ground line (drawn dashed by default) are placed at the baseline.
    The area fill opacity is taken from the effective :class:`AreaParameter`; the
    per-ridge color always comes from the palette.
    """

    _param_class = AreaParameter

    def __init__(
        self,
        positions: Sequence[float],
        y_grid: Sequence[float],
        z: Sequence[Sequence[float]],
        palette: str = "viridis",
        baseline: float = 0.0,
        scatter: tuple[Sequence[float], Sequence[float]] | None = None,
        line: tuple[Sequence[float], Sequence[float]] | None = None,
        params: AreaParameter | None = None,
        outline_params: LineParameter | None = None,
        scatter_params: ScatterParameter | None = None,
        line_params: LineParameter | None = None,
    ) -> None:
        """Store the ridgeline data and the per-layer styling.

        Args:
            positions: One coordinate per ridge along the x axis.
            y_grid: Shared y grid every ridge is evaluated on.
            z: Probability matrix with one row per position and one column per
                ``y_grid`` value.
            palette: Matplotlib colormap sampled for the per-ridge colors.
            baseline: Ground z level for the areas and ground layers.
            scatter: Optional ``(x, y)`` ground scatter placed at ``baseline``.
            line: Optional ``(x, y)`` ground line placed at ``baseline``.
            params: Optional default area styling (fill opacity, edge).
            outline_params: Optional override for the ridge top outlines.
            scatter_params: Optional override for the ground scatter.
            line_params: Optional override for the ground line.

        Raises:
            ValueError: If ``z`` is not ``len(positions) x len(y_grid)``.
        """
        super().__init__(params)
        if len(z) != len(positions):
            raise ValueError("z must have one row per position")
        if any(len(row) != len(y_grid) for row in z):
            raise ValueError("each z row must match the length of y_grid")
        self.positions = positions
        self.y_grid = y_grid
        self.z = z
        self.palette = palette
        self.baseline = baseline
        self._scatter = scatter
        self._line = line
        self._outline_params = outline_params
        self._scatter_params = scatter_params
        self._line_params = line_params

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        for plotter, plotter_params in self._plotters(params):
            plotter.render_matplotlib(canvas, plotter_params)

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        for plotter, plotter_params in self._plotters(params):
            plotter.render_plotly(canvas, plotter_params)

    def _plotters(
        self, params: DataPlotterParameter | dict[str, Any] | None
    ) -> list[tuple[DataPlotter, DataPlotterParameter]]:
        """Build the ordered ``(plotter, params)`` pairs for one render pass."""
        area_defaults = self._effective_params(params)
        alpha = getattr(area_defaults, "alpha", None) or _DEFAULT_AREA_ALPHA
        count = len(self.positions)

        plotters: list[tuple[DataPlotter, DataPlotterParameter]] = []
        for index, position in enumerate(self.positions):
            color = Color.from_palette(self.palette, index, amount=max(count, 2))
            area = AreaParameter(color=color, alpha=alpha)
            plotters.append((RidgeArea(position, self.y_grid, self.z[index], self.baseline), area))
            outline = LineParameter(color=color, linewidth=_DEFAULT_OUTLINE_WIDTH)
            if self._outline_params is not None:
                outline = outline.merge_defaults(self._outline_params)
            row = [float(position)] * len(self.y_grid)
            plotters.append((Line3D(row, self.y_grid, self.z[index]), outline))

        if self._scatter is not None:
            scatter_x, scatter_y = self._scatter
            ground = [self.baseline] * len(scatter_x)
            params_scatter = self._scatter_params or _DEFAULT_SCATTER
            plotters.append((Scatter3D(scatter_x, scatter_y, ground), params_scatter))

        if self._line is not None:
            line_x, line_y = self._line
            ground = [self.baseline] * len(line_x)
            params_line = self._line_params or _DEFAULT_GROUND_LINE
            plotters.append((Line3D(line_x, line_y, ground), params_line))

        return plotters
