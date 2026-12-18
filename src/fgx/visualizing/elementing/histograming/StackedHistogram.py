"""Stacked histogram element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.histograming._shared import plotly_bar_marker
from fgx.visualizing.elementing.histograming.StackedHistogramParameter import (
    StackedHistogramParameter,
)


class StackedHistogram(DataPlotter):
    """Render multiple data series as a stacked bar chart sharing the same bins.

    Both backends compute one set of bin edges over all series together (as
    matplotlib's ``Axes.hist`` does) and bin every series with
    :func:`numpy.histogram`; plotly draws each series as a ``go.Bar`` trace with
    ``barmode="stack"``. Bin counts, strategy names and explicit (even uneven)
    edges therefore give the same bars on both. Non-finite values are ignored.
    """

    _param_class = StackedHistogramParameter

    def __init__(
        self,
        datasets: Sequence[Sequence[float]],
        bins: int | Sequence[float] | str = "auto",
        params: StackedHistogramParameter | None = None,
        weights: Sequence[Sequence[float]] | None = None,
        labels: Sequence[str] | None = None,
    ) -> None:
        """Store the data series, bin specification, and optional styling.

        Args:
            datasets: One inner sequence per stacked series.
            bins: Bin count, explicit edges, or a :func:`numpy.histogram_bin_edges`
                strategy name (e.g. ``"auto"``).
            params: Optional default styling.
            weights: Optional per-sample weights, one inner sequence per series
                (matching ``datasets``); bar heights sum the weights instead of
                counting samples. Use it to render proportions rather than counts.
            labels: Optional legend label per series. On plotly each labelled
                series becomes a legend entry (its legend group is the label);
                on matplotlib the labels are attached to the bars, so
                ``Axes.legend`` lists them.

        Raises:
            ValueError: If ``weights`` is given but does not match ``datasets``,
                or ``labels`` does not have one entry per series.
        """
        super().__init__(params)
        if weights is not None:
            if len(weights) != len(datasets) or any(
                len(w) != len(d) for w, d in zip(weights, datasets, strict=True)
            ):
                raise ValueError("weights must match the shape of datasets")
        if labels is not None and len(labels) != len(datasets):
            raise ValueError("labels must have one entry per series in datasets")
        self.datasets = datasets
        self.bins = bins
        self.weights = weights
        self.labels = list(labels) if labels is not None else None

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
        """Draw the stacked histogram with ``Axes.hist(..., stacked=True)``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If the effective ``colors`` do not match the series count
                or ``bins`` is not a valid bin specification.
        """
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
        if self.labels is not None:
            kwargs["label"] = self.labels
        canvas.ax().hist(
            [list(series) for series in self.datasets],
            bins=self.bins,
            stacked=True,
            **kwargs,
        )

    def _binned(self) -> tuple[list[np.ndarray], np.ndarray]:
        """Return the per-series bar heights and the bin edges shared by every series."""
        values = [as_float_array(series) for series in self.datasets]
        weights = (
            [as_float_array(series) for series in self.weights]
            if self.weights is not None
            else [np.ones(series.size) for series in values]
        )
        finite = [
            np.isfinite(series) & np.isfinite(weight)
            for series, weight in zip(values, weights, strict=True)
        ]
        values = [series[keep] for series, keep in zip(values, finite, strict=True)]
        weights = [weight[keep] for weight, keep in zip(weights, finite, strict=True)]
        pooled_weights = np.concatenate(weights) if self.weights is not None else None
        edges = np.histogram_bin_edges(np.concatenate(values), self.bins, weights=pooled_weights)
        heights = [
            np.histogram(series, bins=edges, weights=weight)[0].astype(float)
            for series, weight in zip(values, weights, strict=True)
        ]
        return heights, edges

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw one ``go.Bar`` trace per series and stack them.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If the effective ``colors`` do not match the series count
                or ``bins`` is not a valid bin specification.
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        colors = self._resolved_colors(effective)
        if not self.datasets:
            return
        alpha = None
        edge_color = None
        if isinstance(effective, StackedHistogramParameter):
            alpha = effective.alpha
            if effective.edge_color is not None:
                edge_color = effective._color_to_plotly(effective.edge_color)
        heights, edges = self._binned()
        centers = (edges[:-1] + edges[1:]) / 2.0
        widths = np.diff(edges)
        traces: list[Any] = []
        for index, series_heights in enumerate(heights):
            marker: dict[str, Any] = {}
            if colors is not None:
                marker["color"] = effective._color_to_plotly(colors[index])
            if edge_color is not None:
                marker["line"] = {"color": edge_color}
            trace_kwargs: dict[str, Any] = {"showlegend": False}
            if marker:
                trace_kwargs["marker"] = plotly_bar_marker(marker)
            if alpha is not None:
                trace_kwargs["opacity"] = alpha
            if self.labels is not None:
                label = self.labels[index]
                trace_kwargs.update(name=label, legendgroup=label, showlegend=True)
            traces.append(go.Bar(x=centers, y=series_heights, width=widths, **trace_kwargs))
        figure = canvas.fig()
        figure.add_traces(traces)
        figure.update_layout(barmode="stack")
