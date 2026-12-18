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
from fgx.visualizing.surfacing.WallArea import WallArea

_DEFAULT_AREA_ALPHA = 0.6
_DEFAULT_OUTLINE_WIDTH = 1.5
_DEFAULT_SCATTER = ScatterParameter(color=Color.from_name("grey"), size=12.0, alpha=0.35)
_DEFAULT_GROUND_LINE = LineParameter(
    color=Color.from_name("darkgreen"), linewidth=2.0, linestyle="--"
)
_DEFAULT_WALL_LINE = LineParameter(color=Color.from_name("darkgreen"), linewidth=2.0)
_DEFAULT_WALL_ALPHA = 0.3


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
        wall: tuple[Sequence[float], Sequence[float]] | None = None,
        wall_y: float | None = None,
        wall_alpha: float = _DEFAULT_WALL_ALPHA,
        wall_points: tuple[Sequence[float], Sequence[float]] | None = None,
        params: AreaParameter | None = None,
        outline_params: LineParameter | None = None,
        scatter_params: ScatterParameter | None = None,
        line_params: LineParameter | None = None,
        wall_params: LineParameter | None = None,
        wall_point_params: ScatterParameter | None = None,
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
            wall: Optional ``(x, z)`` curve drawn as a filled back-wall curtain
                (line + area) at a fixed y, e.g. a normalization-factor profile.
            wall_y: y coordinate of the wall; defaults to the last ``y_grid`` value.
            wall_alpha: Fill opacity of the wall area.
            wall_points: Optional ``(x, z)`` markers drawn on the wall (e.g. the
                sampled feature values on the curtain curve).
            params: Optional default area styling (fill opacity, edge).
            outline_params: Optional override for the ridge top outlines.
            scatter_params: Optional override for the ground scatter.
            line_params: Optional override for the ground line.
            wall_params: Optional override for the wall line/area color.
            wall_point_params: Optional override for the wall markers.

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
        self._wall = wall
        self._wall_y = wall_y
        self._wall_alpha = wall_alpha
        self._wall_points = wall_points
        self._outline_params = outline_params
        self._scatter_params = scatter_params
        self._line_params = line_params
        self._wall_params = wall_params
        self._wall_point_params = wall_point_params

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw every layer back to front on a 3D matplotlib canvas.

        The order is the ground scatter, the ground line, the back wall, then
        each ridge area with its outline from the far position to the near one.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site area styling (an :class:`AreaParameter`
                or a dict of its attributes); only its ``alpha`` is used, as the
                fill opacity of every ridge.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        for plotter, plotter_params in self._plotters(params):
            plotter.render_matplotlib(canvas, plotter_params)

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add every layer back to front to a plotly 3D figure.

        The order is the ground scatter, the ground line, the back wall, then
        each ridge area with its outline from the far position to the near one.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site area styling (an :class:`AreaParameter`
                or a dict of its attributes); only its ``alpha`` is used, as the
                fill opacity of every ridge.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        for plotter, plotter_params in self._plotters(params):
            plotter.render_plotly(canvas, plotter_params)

    def _plotters(
        self, params: DataPlotterParameter | dict[str, Any] | None
    ) -> list[tuple[DataPlotter, DataPlotterParameter]]:
        """Build the ordered ``(plotter, params)`` pairs for one render pass.

        Layers are drawn back-to-front so nearer content stays legible: the
        ground scatter first, then the ground (mean) line, the back-wall curtain,
        and finally the ridge areas from the far position to the near one.
        """
        area_defaults = self._effective_params(params)
        alpha = getattr(area_defaults, "alpha", None) or _DEFAULT_AREA_ALPHA
        count = len(self.positions)

        plotters: list[tuple[DataPlotter, DataPlotterParameter]] = []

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

        if self._wall is not None:
            plotters.extend(self._wall_plotters())

        # Ridge areas from the far position to the near one, each with its outline.
        for index in reversed(range(count)):
            position = self.positions[index]
            color = Color.from_palette(self.palette, index, amount=max(count, 2))
            area = AreaParameter(color=color, alpha=alpha)
            plotters.append((RidgeArea(position, self.y_grid, self.z[index], self.baseline), area))
            # The palette default supplies the per-ridge color (and a fallback
            # width); any explicit outline_params (width / alpha / linestyle) win.
            palette_outline = LineParameter(color=color, linewidth=_DEFAULT_OUTLINE_WIDTH)
            outline = (
                self._outline_params.merge_defaults(palette_outline)
                if self._outline_params is not None
                else palette_outline
            )
            row = [float(position)] * len(self.y_grid)
            plotters.append((Line3D(row, self.y_grid, self.z[index]), outline))

        return plotters

    def _wall_plotters(self) -> list[tuple[DataPlotter, DataPlotterParameter]]:
        """Return the back-wall curtain (filled area + top line + markers) plotters."""
        assert self._wall is not None
        wall_x, wall_z = self._wall
        wall_y = self._wall_y if self._wall_y is not None else float(self.y_grid[-1])
        line = self._wall_params or _DEFAULT_WALL_LINE
        fill = AreaParameter(color=line.color, alpha=self._wall_alpha)
        plotters: list[tuple[DataPlotter, DataPlotterParameter]] = [
            (WallArea(wall_x, wall_z, wall_y, self.baseline), fill),
            (Line3D(list(wall_x), [wall_y] * len(wall_x), list(wall_z)), line),
        ]
        if self._wall_points is not None:
            point_x, point_z = self._wall_points
            point_params = self._wall_point_params or ScatterParameter(color=line.color, size=18.0)
            plotters.append(
                (Scatter3D(list(point_x), [wall_y] * len(point_x), list(point_z)), point_params)
            )
        return plotters
