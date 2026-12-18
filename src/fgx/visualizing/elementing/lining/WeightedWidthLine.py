"""Polyline element with per-segment widths."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.collections import LineCollection

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining._shared import (
    MAX_PLOTLY_LEVELS,
    as_segment_list,
    joined_path,
    polyline_segments,
    quantize_levels,
)
from fgx.visualizing.elementing.lining.WeightedWidthLineParameter import (
    WeightedWidthLineParameter,
)


class WeightedWidthLine(DataPlotter):
    """Render a polyline where each segment has an independent absolute width.

    Matplotlib draws every segment in one ``LineCollection``. Plotly groups the
    segment widths into at most 16 width levels and draws one ``None``-separated
    trace per level (consecutive segments of a level are joined), so the trace
    count stays bounded for long lines. A segment with a non-finite endpoint or
    width is not drawn (a gap).
    """

    _param_class = WeightedWidthLineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        widths: Sequence[float],
        params: WeightedWidthLineParameter | None = None,
    ) -> None:
        """Store the polyline coordinates, per-segment widths, and styling.

        Args:
            x: Vertex x coordinates.
            y: Vertex y coordinates.
            widths: Absolute line width for each segment (``len(x) - 1`` values).
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length, or if ``widths``
                does not have ``len(x) - 1`` values.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(widths) != len(x) - 1:
            raise ValueError("widths must have length len(x) - 1")
        self.x = x
        self.y = y
        self.widths = widths

    def _segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the drawable segments, their continuity flags and their widths."""
        polyline = (as_float_array(self.x), as_float_array(self.y))
        return polyline_segments([polyline], [as_float_array(self.widths)])

    @staticmethod
    def _style(effective: DataPlotterParameter) -> tuple[Color | None, float | None]:
        """Return the optional line color and the optional overall opacity."""
        if isinstance(effective, WeightedWidthLineParameter):
            return effective.color, effective.alpha
        return None, None

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the segments as one ``LineCollection`` with per-segment widths.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling overriding the stored params.
        """
        effective = self._effective_params(params)
        segments, _, widths = self._segments()
        if segments.shape[0] == 0:
            return
        color, alpha = self._style(effective)
        kwargs: dict[str, Any] = {"linewidths": widths}
        if color is not None:
            kwargs["colors"] = [color.to_rgba()]
        if alpha is not None:
            kwargs["alpha"] = alpha
        collection = LineCollection(as_segment_list(segments), **kwargs)
        ax = canvas.ax()
        ax.add_collection(collection)
        ax.autoscale_view()

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw at most 16 traces, one per width level.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        segments, continues, widths = self._segments()
        if segments.shape[0] == 0:
            return
        color, alpha = self._style(effective)
        # Without a color, use matplotlib's default line color ("C0") so an
        # uncolored line looks the same on both backends. The opacity goes into
        # the line color so overlapping width levels compound like matplotlib.
        line_color = color if color is not None else Color.from_name("C0")
        if alpha is not None:
            line_color = line_color.set_opacity(alpha)
        plotly_color = effective._color_to_plotly(line_color)
        labels, levels = quantize_levels(widths, MAX_PLOTLY_LEVELS)
        traces: list[Any] = []
        for level_index, level in enumerate(levels):
            xs, ys = joined_path(segments, continues, labels == level_index)
            traces.append(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line={"color": plotly_color, "width": float(level)},
                    connectgaps=False,
                    showlegend=False,
                )
            )
        canvas.fig().add_traces(traces)
