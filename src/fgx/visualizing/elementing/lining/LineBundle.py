"""Bundle of polylines sharing one style, rendered as a single artist."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
from matplotlib.collections import LineCollection

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining.LineParameter import LineParameter

_DEFAULT_COLOR = Color((0.0, 0.0, 0.0, 1.0))

_Polyline = tuple[Sequence[float], Sequence[float]]


class LineBundle(DataPlotter):
    """Render many polylines that share one color, width and opacity.

    Because every polyline uses the same style, matplotlib draws them as a
    single :class:`~matplotlib.collections.LineCollection` and plotly as one
    ``None``-separated trace -- far cheaper than one artist per line for large
    line counts (e.g. hundreds of ICE curves). Polylines may differ in length,
    so masked per-instance segments are supported directly.
    """

    _param_class = LineParameter

    def __init__(
        self,
        polylines: Sequence[_Polyline],
        params: LineParameter | None = None,
    ) -> None:
        """Store the polylines and optional shared styling.

        Args:
            polylines: One ``(x, y)`` pair per line; each pair must have matching
                lengths. Lines with fewer than two vertices are dropped.
            params: Optional shared line styling (color, linewidth, alpha).

        Raises:
            ValueError: If any polyline has mismatched ``x`` and ``y`` lengths.
        """
        super().__init__(params)
        cleaned: list[tuple[list[float], list[float]]] = []
        for xs, ys in polylines:
            xs_list = [float(v) for v in xs]
            ys_list = [float(v) for v in ys]
            if len(xs_list) != len(ys_list):
                raise ValueError("each polyline must have matching x and y lengths")
            if len(xs_list) >= 2:
                cleaned.append((xs_list, ys_list))
        self._polylines = cleaned

    def _style(self, effective: DataPlotterParameter) -> tuple[Color, float | None, float | None]:
        color = _DEFAULT_COLOR
        linewidth: float | None = None
        alpha: float | None = None
        if isinstance(effective, LineParameter):
            if effective.color is not None:
                color = effective.color
            linewidth = effective.linewidth
            alpha = effective.alpha
        return color, linewidth, alpha

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        if not self._polylines:
            return
        effective = self._effective_params(params)
        color, linewidth, alpha = self._style(effective)
        opacity = alpha if alpha is not None else color.to_rgba()[3]
        segments = [list(zip(xs, ys, strict=True)) for xs, ys in self._polylines]
        kwargs: dict[str, Any] = {"colors": [color.set_opacity(opacity).to_rgba()]}
        if linewidth is not None:
            kwargs["linewidths"] = [linewidth]
        collection = LineCollection(segments, **kwargs)
        ax = canvas.ax()
        ax.add_collection(collection)
        ax.autoscale_view()

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        if not self._polylines:
            return
        effective = self._effective_params(params)
        color, linewidth, alpha = self._style(effective)
        opacity = alpha if alpha is not None else color.to_rgba()[3]
        xs_all: list[float | None] = []
        ys_all: list[float | None] = []
        for xs, ys in self._polylines:
            xs_all.extend(xs)
            ys_all.extend(ys)
            xs_all.append(None)
            ys_all.append(None)
        line: dict[str, Any] = {"color": effective._color_to_plotly(color.set_opacity(1.0))}
        if linewidth is not None:
            line["width"] = linewidth
        canvas.fig().add_trace(
            go.Scatter(
                x=xs_all,
                y=ys_all,
                mode="lines",
                line=line,
                opacity=float(opacity),
                showlegend=False,
            )
        )
