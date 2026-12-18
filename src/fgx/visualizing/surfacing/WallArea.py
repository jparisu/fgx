"""Filled vertical area standing on the back wall of a 3D ridgeline scene."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # type: ignore[import-untyped]

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter
from fgx.visualizing.surfacing._shared import curtain_mesh, curtain_polygons


class WallArea(DataPlotter):
    """Render a filled area between a curve and a baseline on a fixed-``y`` wall.

    The area stands in the ``(x, z)`` plane at a constant ``y_position`` — the
    perpendicular counterpart of :class:`RidgeArea`. It is used to draw a summary
    curve (e.g. the l-PDP normalization factor over the study feature) as a
    back-wall curtain behind the parallel ridges.
    """

    _param_class = AreaParameter

    def __init__(
        self,
        x: Sequence[float],
        z: Sequence[float],
        y_position: float,
        baseline: float = 0.0,
        params: AreaParameter | None = None,
    ) -> None:
        """Store the curve, the wall position, the baseline and optional styling.

        Args:
            x: Curve coordinates on the x (study-feature) axis.
            z: Curve heights on the z axis; one per ``x``.
            y_position: Constant y coordinate of the wall the area stands on.
            baseline: Constant lower boundary on the z axis; defaults to ``0.0``.
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``z`` differ in length.
        """
        super().__init__(params)
        if len(x) != len(z):
            raise ValueError("x and z must have the same length")
        self.x = x
        self.z = z
        self.y_position = y_position
        self.baseline = baseline

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the area as a ``Poly3DCollection`` (one polygon per finite run).

        Args:
            canvas: Target matplotlib 3D canvas.
            params: Optional call-site styling overriding the stored params.
        """
        effective = self._effective_params(params)
        polygons = self._polygons()
        if not polygons:
            return
        polygon = Poly3DCollection(polygons)
        if isinstance(effective, AreaParameter):
            if effective.color is not None:
                polygon.set_facecolor(effective.color.to_rgba())
            if effective.alpha is not None:
                polygon.set_alpha(effective.alpha)
            polygon.set_edgecolor(
                effective.edge_color.to_rgba() if effective.edge_color is not None else "none"
            )
            if effective.edge_width is not None:
                polygon.set_linewidth(effective.edge_width)
        canvas.ax().add_collection3d(polygon)  # type: ignore[attr-defined]

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the area as one ``go.Mesh3d`` trace.

        Args:
            canvas: Target plotly 3D canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        xs, ys, zs, i, j, k = self._mesh()
        mesh_kwargs: dict[str, Any] = {"i": i, "j": j, "k": k, "hoverinfo": "skip"}
        if isinstance(effective, AreaParameter):
            fillcolor = effective.plotly_fillcolor()
            if fillcolor is not None:
                mesh_kwargs["color"] = fillcolor
            if effective.alpha is not None:
                mesh_kwargs["opacity"] = effective.alpha
        canvas.fig().add_trace(go.Mesh3d(x=xs, y=ys, z=zs, **mesh_kwargs))

    def _polygons(self) -> list[np.ndarray]:
        """Return one closed ``(x, y, z)`` polygon per run of finite curve points."""
        polygons: list[np.ndarray] = []
        for outline in curtain_polygons(
            as_float_array(self.x), as_float_array(self.z), self.baseline
        ):
            wall = np.full(len(outline), float(self.y_position))
            polygons.append(np.column_stack((outline[:, 0], wall, outline[:, 1])))
        return polygons

    def _mesh(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return mesh coordinates and triangle indices for the filled band."""
        xs, zs, i, j, k = curtain_mesh(
            as_float_array(self.x), as_float_array(self.z), self.baseline
        )
        return xs, np.full(xs.size, float(self.y_position)), zs, i, j, k
