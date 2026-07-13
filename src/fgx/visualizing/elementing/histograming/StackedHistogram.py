"""Stacked histogram element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.histograming.StackedHistogramParameter import (
    StackedHistogramParameter,
)


class StackedHistogram(DataPlotter):
    """Render multiple data series as a stacked bar chart sharing the same bins."""

    _param_class = StackedHistogramParameter

    def __init__(
        self,
        datasets: Sequence[Sequence[float]],
        bins: int | Sequence[float] | str = "auto",
        params: StackedHistogramParameter | None = None,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> None:
        """Store the data series, bin specification, and optional styling.

        Args:
            datasets: One inner sequence per stacked series.
            bins: Bin count, explicit edges, or a strategy name; forwarded to
                the backend without conversion.
            params: Optional default styling.
            weights: Optional per-sample weights, one inner sequence per series
                (matching ``datasets``); bar heights sum the weights instead of
                counting samples. Use it to render proportions rather than counts.

        Raises:
            ValueError: If ``weights`` is given but does not match ``datasets``.
        """
        super().__init__(params)
        if weights is not None:
            if len(weights) != len(datasets) or any(
                len(w) != len(d) for w, d in zip(weights, datasets, strict=True)
            ):
                raise ValueError("weights must match the shape of datasets")
        self.datasets = datasets
        self.bins = bins
        self.weights = weights

    def _resolved_colors(self, effective: DataPlotterParameter) -> Sequence[Any] | None:
        if isinstance(effective, StackedHistogramParameter) and effective.colors is not None:
            if len(effective.colors) != len(self.datasets):
                raise ValueError("colors length must equal len(datasets)")
            return effective.colors
        return None

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        colors = self._resolved_colors(effective)
        kwargs: dict[str, Any] = {}
        if colors is not None:
            kwargs["color"] = [c.to_rgba() for c in colors]
        if isinstance(effective, StackedHistogramParameter):
            if effective.alpha is not None:
                kwargs["alpha"] = effective.alpha
            if effective.edge_color is not None:
                kwargs["edgecolor"] = effective.edge_color.to_rgba()
        if self.weights is not None:
            kwargs["weights"] = [list(w) for w in self.weights]
        canvas.ax().hist(
            [list(series) for series in self.datasets],
            bins=self.bins,
            stacked=True,
            **kwargs,
        )

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        colors = self._resolved_colors(effective)
        alpha = None
        edge_color = None
        if isinstance(effective, StackedHistogramParameter):
            alpha = effective.alpha
            if effective.edge_color is not None:
                edge_color = effective._color_to_plotly(effective.edge_color)
        fig = canvas.fig()
        for index, series in enumerate(self.datasets):
            marker: dict[str, Any] = {}
            if colors is not None:
                marker["color"] = effective._color_to_plotly(colors[index])
            if edge_color is not None:
                marker["line"] = {"color": edge_color}
            trace_kwargs: dict[str, Any] = {}
            if marker:
                trace_kwargs["marker"] = marker
            if alpha is not None:
                trace_kwargs["opacity"] = alpha
            if isinstance(self.bins, int):
                trace_kwargs["nbinsx"] = self.bins
            if self.weights is not None:
                trace_kwargs["y"] = list(self.weights[index])
                trace_kwargs["histfunc"] = "sum"
            fig.add_trace(go.Histogram(x=list(series), **trace_kwargs))
        fig.update_layout(barmode="stack")
