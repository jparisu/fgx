"""Histogram element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.histograming._shared import plotly_bar_marker
from fgx.visualizing.elementing.histograming.HistogramParameter import HistogramParameter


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
    ) -> None:
        """Store the data array, bin specification, and optional styling.

        Args:
            data: The 1-D values to bin.
            bins: Bin count, explicit edges, or a :func:`numpy.histogram_bin_edges`
                strategy name (e.g. ``"auto"``).
            params: Optional default styling.
        """
        super().__init__(params)
        self.data = data
        self.bins = bins

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the histogram with ``Axes.hist``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If ``bins`` is not a valid bin specification.
        """
        effective = self._effective_params(params)
        canvas.ax().hist(self.data, bins=self.bins, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the numpy-binned counts (or densities) as one ``go.Bar`` trace.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If ``bins`` is not a valid bin specification.
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        values = as_float_array(self.data)
        values = values[np.isfinite(values)]
        heights: np.ndarray
        edges: np.ndarray
        if isinstance(effective, HistogramParameter) and effective.density:
            heights, edges = np.histogram(values, bins=self.bins, density=True)
        else:
            heights, edges = np.histogram(values, bins=self.bins)
        trace_kwargs = effective.to_plotly()
        trace_kwargs.pop("histnorm", None)
        if "marker" in trace_kwargs:
            trace_kwargs["marker"] = plotly_bar_marker(trace_kwargs["marker"])
        canvas.fig().add_trace(
            go.Bar(
                x=(edges[:-1] + edges[1:]) / 2.0,
                y=heights.astype(float),
                width=np.diff(edges),
                showlegend=False,
                **trace_kwargs,
            )
        )
