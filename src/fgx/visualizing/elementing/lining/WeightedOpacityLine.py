"""Polyline element with per-segment opacity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.collections import LineCollection

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.lining._shared import (
    MAX_PLOTLY_LEVELS,
    as_segment_list,
    joined_path,
    polyline_segments,
    quantize_levels,
    segment_values,
)
from fgx.visualizing.elementing.lining.WeightedOpacityLineParameter import (
    WeightedOpacityLineParameter,
)
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel

_DEFAULT_COLOR = Color((0.0, 0.0, 0.0, 1.0))


class WeightedOpacityLine(DataPlotter):
    """Render a polyline where each segment's opacity is set by a weight.

    Matplotlib draws every segment in one ``LineCollection`` with its own
    opacity. Plotly groups the segment opacities into at most 16 opacity levels
    and draws one ``None``-separated trace per level (consecutive segments of a
    level are joined), so the trace count stays bounded for long lines. A
    segment with a non-finite endpoint or weight is not drawn (a gap).
    """

    _param_class = WeightedOpacityLineParameter

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        weights: Sequence[float],
        params: WeightedOpacityLineParameter | None = None,
    ) -> None:
        """Store the polyline coordinates, per-segment weights, and styling.

        Args:
            x: Vertex x coordinates.
            y: Vertex y coordinates.
            weights: Opacity in [0, 1] for each segment (``len(x) - 1`` values),
                or for each point (``len(x)`` values; a segment takes the mean of
                its two points).
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length, or if ``weights``
                has neither ``len(x) - 1`` nor ``len(x)`` values.
        """
        super().__init__(params)
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        self.x = x
        self.y = y
        self.weights = segment_values(weights, len(x), "weights")

    def _segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the drawable segments, their continuity flags and their opacities."""
        polyline = (as_float_array(self.x), as_float_array(self.y))
        segments, continues, weights = polyline_segments([polyline], [as_float_array(self.weights)])
        return segments, continues, np.clip(weights, 0.0, 1.0)

    def _base_color(self, effective: DataPlotterParameter) -> Color:
        if isinstance(effective, WeightedOpacityLineParameter) and effective.color is not None:
            return effective.color
        return _DEFAULT_COLOR

    def render_matplotlib(
        self,
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the segments as one ``LineCollection`` with per-segment opacity.

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling overriding the stored params.
        """
        effective = self._effective_params(params)
        segments, _, weights = self._segments()
        if segments.shape[0] == 0:
            return
        r, g, b, _ = self._base_color(effective).to_rgba()
        colors = np.column_stack(
            (np.full(weights.size, r), np.full(weights.size, g), np.full(weights.size, b), weights)
        )
        kwargs: dict[str, Any] = {"colors": colors}
        if isinstance(effective, WeightedOpacityLineParameter) and effective.linewidth is not None:
            kwargs["linewidths"] = effective.linewidth
        collection = LineCollection(as_segment_list(segments), **kwargs)
        ax = panel.ax()
        ax.add_collection(collection)
        ax.autoscale_view()

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw at most 16 traces, one per opacity level.

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        segments, continues, weights = self._segments()
        if segments.shape[0] == 0:
            return
        base = self._base_color(effective)
        linewidth = None
        if isinstance(effective, WeightedOpacityLineParameter):
            linewidth = effective.linewidth
        labels, levels = quantize_levels(weights, MAX_PLOTLY_LEVELS)
        traces: list[Any] = []
        for level_index, level in enumerate(levels):
            xs, ys = joined_path(segments, continues, labels == level_index)
            # The opacity goes into the line color so overlapping segments
            # compound like matplotlib's translucent segments.
            line: dict[str, Any] = {
                "color": effective._color_to_plotly(base.set_opacity(float(level)))
            }
            if linewidth is not None:
                line["width"] = linewidth
            traces.append(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=line,
                    connectgaps=False,
                    showlegend=False,
                )
            )
        panel.fig().add_traces(traces)
