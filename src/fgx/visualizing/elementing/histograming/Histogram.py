"""Histogram element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.histograming._shared import plotly_bar_marker
from fgx.visualizing.elementing.histograming.HistogramParameter import HistogramParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel


class Histogram(DataPlotter):
    """Render the frequency distribution of a 1-D data array as a bar chart.

    Both backends bin the data with :func:`numpy.histogram` (matplotlib's
    ``Axes.hist`` does so internally; plotly draws the resulting counts as a
    ``go.Bar`` trace), so a bin count, a strategy name or explicit edges give
    the same bars on both. Non-finite values are ignored.
    """

    _param_class = HistogramParameter

    def __init__(
        self,
        data: Sequence[float],
        bins: int | Sequence[float] | str = "auto",
        params: HistogramParameter | None = None,
        weights: Sequence[float] | None = None,
    ) -> None:
        """Store the data array, bin specification, and optional styling.

        Args:
            data: The 1-D values to bin.
            bins: Bin count, explicit edges, or a :func:`numpy.histogram_bin_edges`
                strategy name (e.g. ``"auto"``).
            params: Optional default styling.
            weights: Optional weight of each value (matching ``data``); a bar's
                height sums the weights of its values instead of counting them,
                as in :func:`numpy.histogram`.

        Raises:
            ValueError: If ``weights`` does not have one entry per value.
        """
        super().__init__(params)
        if weights is not None and len(weights) != len(data):
            raise ValueError("weights must have one entry per value of data")
        self.data = data
        self.bins = bins
        self.weights = weights

    def render_matplotlib(
        self,
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the histogram with ``Axes.hist``.

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If ``bins`` is not a valid bin specification.
        """
        effective = self._effective_params(params)
        panel.ax().hist(
            self.data, bins=self.bins, weights=self.weights, **effective.to_matplotlib()
        )

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the numpy-binned counts (or densities) as one ``go.Bar`` trace.

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If ``bins`` is not a valid bin specification.
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        values = as_float_array(self.data)
        finite = np.isfinite(values)
        weights = None if self.weights is None else as_float_array(self.weights)[finite]
        values = values[finite]
        heights: np.ndarray
        edges: np.ndarray
        if isinstance(effective, HistogramParameter) and effective.density:
            heights, edges = np.histogram(values, bins=self.bins, weights=weights, density=True)
        else:
            heights, edges = np.histogram(values, bins=self.bins, weights=weights)
        trace_kwargs = effective.to_plotly()
        trace_kwargs.pop("histnorm", None)
        if "marker" in trace_kwargs:
            trace_kwargs["marker"] = plotly_bar_marker(trace_kwargs["marker"])
        panel.fig().add_trace(
            go.Bar(
                x=(edges[:-1] + edges[1:]) / 2.0,
                y=heights.astype(float),
                width=np.diff(edges),
                showlegend=False,
                **trace_kwargs,
            )
        )
