"""Filled vertical area standing at a fixed position along a 3D ridge axis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # type: ignore[import-untyped]

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class RidgeArea(DataPlotter):
    """Render a filled area between a curve and a baseline at a fixed ridge position.

    The area stands in the ``(y, z)`` plane at a constant coordinate ``position``
    along the ridge (x) axis, so several ridges rendered at increasing positions
    form the parallel-areas ridgeline plot.
    """

    _param_class = AreaParameter

    def __init__(
        self,
        position: float,
        y: Sequence[float],
        z: Sequence[float],
        baseline: float = 0.0,
        params: AreaParameter | None = None,
    ) -> None:
        """Store the ridge position, the curve, the baseline and optional styling.

        Args:
            position: Constant coordinate on the ridge (x) axis for this area.
            y: Curve coordinates on the y axis (shared prediction grid).
            z: Curve heights on the z axis (probability); one per ``y``.
            baseline: Constant lower boundary on the z axis; defaults to ``0.0``.
            params: Optional default styling.

        Raises:
            ValueError: If ``y`` and ``z`` differ in length.
        """
        super().__init__(params)
        if len(y) != len(z):
            raise ValueError("y and z must have the same length")
        self.position = position
        self.y = y
        self.z = z
        self.baseline = baseline

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        vertices = self._polygon_vertices()
        polygon = Poly3DCollection([vertices])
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
        top = [(self.position, float(yi), float(zi)) for yi, zi in zip(self.y, self.z, strict=True)]
        bottom = [
            (self.position, float(self.y[-1]), self.baseline),
            (self.position, float(self.y[0]), self.baseline),
        ]
        return top + bottom

    def _mesh(
        self,
    ) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int]]:
        """Return mesh coordinates and triangle indices for the filled band."""
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for yi, zi in zip(self.y, self.z, strict=True):
            xs.extend([self.position, self.position])
            ys.extend([float(yi), float(yi)])
            zs.extend([self.baseline, float(zi)])
        i: list[int] = []
        j: list[int] = []
        k: list[int] = []
        for index in range(len(self.y) - 1):
            bottom_0, top_0 = 2 * index, 2 * index + 1
            bottom_1, top_1 = 2 * (index + 1), 2 * (index + 1) + 1
            i.extend([bottom_0, bottom_0])
            j.extend([bottom_1, top_1])
            k.extend([top_1, top_0])
        return xs, ys, zs, i, j, k
