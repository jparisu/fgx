"""Filled vertical area standing on the back wall of a 3D ridgeline scene."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # type: ignore[import-untyped]

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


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
        effective = self._effective_params(params)
        polygon = Poly3DCollection([self._polygon_vertices()])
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

    def _polygon_vertices(self) -> list[tuple[float, float, float]]:
        """Return the closed polygon vertices in ``(x, y, z)`` space."""
        top = [
            (float(xi), self.y_position, float(zi))
            for xi, zi in zip(self.x, self.z, strict=True)
        ]
        bottom = [
            (float(self.x[-1]), self.y_position, self.baseline),
            (float(self.x[0]), self.y_position, self.baseline),
        ]
        return top + bottom

    def _mesh(
        self,
    ) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int]]:
        """Return mesh coordinates and triangle indices for the filled band."""
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for xi, zi in zip(self.x, self.z, strict=True):
            xs.extend([float(xi), float(xi)])
            ys.extend([self.y_position, self.y_position])
            zs.extend([self.baseline, float(zi)])
        i: list[int] = []
        j: list[int] = []
        k: list[int] = []
        for index in range(len(self.x) - 1):
            bottom_0, top_0 = 2 * index, 2 * index + 1
            bottom_1, top_1 = 2 * (index + 1), 2 * (index + 1) + 1
            i.extend([bottom_0, bottom_0])
            j.extend([bottom_1, top_1])
            k.extend([top_1, top_0])
        return xs, ys, zs, i, j, k
