"""Histogram element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.histograming.HistogramParameter import HistogramParameter


class Histogram(DataPlotter):
    """Render the frequency distribution of a 1-D data array as a bar chart."""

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
            bins: Bin count, explicit edges, or a strategy name; forwarded to
                the backend without conversion.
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
        effective = self._effective_params(params)
        canvas.ax().hist(self.data, bins=self.bins, **effective.to_matplotlib())

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        effective = self._effective_params(params)
        trace_kwargs = effective.to_plotly()
        if isinstance(self.bins, int):
            trace_kwargs["nbinsx"] = self.bins
        canvas.fig().add_trace(go.Histogram(x=list(self.data), **trace_kwargs))
