"""Stacked filled-area element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning.StackedAreaParameter import StackedAreaParameter


class StackedArea(DataPlotter):
    """Render multiple filled bands stacked vertically over a shared x axis."""

    _param_class = StackedAreaParameter

    def __init__(
        self,
        x: Sequence[float],
        ys: Sequence[Sequence[float]],
        params: StackedAreaParameter | None = None,
    ) -> None:
        """Store the shared x axis and cumulative series.

        Args:
            x: Shared x coordinates.
            ys: One inner sequence per band; bands stack cumulatively.
            params: Optional default styling.

        Raises:
            ValueError: If any series length differs from ``len(x)``.
        """
        super().__init__(params)
        for series in ys:
            if len(series) != len(x):
                raise ValueError("every series in ys must match the length of x")
        self.x = x
        self.ys = ys

    def _resolved_colors(self, effective: DataPlotterParameter) -> Sequence[Any] | None:
        if isinstance(effective, StackedAreaParameter) and effective.colors is not None:
            if len(effective.colors) != len(self.ys):
                raise ValueError("colors length must equal len(ys)")
            return effective.colors
        return None

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        colors = self._resolved_colors(effective)
        alpha = effective.alpha if isinstance(effective, StackedAreaParameter) else None
        ax = canvas.ax()
        lower = [0.0] * len(self.x)
        for index, series in enumerate(self.ys):
            upper = [lo + value for lo, value in zip(lower, series, strict=True)]
            kwargs: dict[str, Any] = {}
            if colors is not None:
                kwargs["facecolor"] = colors[index].to_rgba()
            if alpha is not None:
                kwargs["alpha"] = alpha
            ax.fill_between(self.x, lower, upper, **kwargs)
            lower = upper

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        colors = self._resolved_colors(effective)
        alpha = effective.alpha if isinstance(effective, StackedAreaParameter) else None
        fig = canvas.fig()
        for index, series in enumerate(self.ys):
            trace_kwargs: dict[str, Any] = {
                "stackgroup": "one",
                "mode": "lines",
                "line": {"width": 0},
                "showlegend": False,
            }
            if colors is not None:
                color = colors[index]
                if alpha is not None:
                    color = color.set_opacity(alpha)
                trace_kwargs["fillcolor"] = effective._color_to_plotly(color)
            fig.add_trace(go.Scatter(x=list(self.x), y=list(series), **trace_kwargs))
