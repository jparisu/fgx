"""Bundle of polylines sharing one style, rendered as a single artist."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.collections import LineCollection

from fgx.visualizing._shared import as_float_array, finite_runs, require_plotly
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
from fgx.visualizing.elementing.lining.LineParameter import LineParameter

_DEFAULT_COLOR = Color((0.0, 0.0, 0.0, 1.0))

_Coordinates = Sequence[float] | np.ndarray
_Polyline = tuple[_Coordinates, _Coordinates]


class LineBundle(DataPlotter):
    """Render many polylines that share one color, width and opacity.

    Because every polyline uses the same style, matplotlib draws them as a
    single :class:`~matplotlib.collections.LineCollection` and plotly as one
    ``None``-separated trace -- far cheaper than one artist per line for large
    line counts (e.g. hundreds of ICE curves). Polylines may differ in length,
    so masked per-instance segments are supported directly. A non-finite
    vertex (NaN or infinity) splits its polyline (a gap).

    With ``widths`` every segment gets its own line width (e.g. width-weighted
    l-ICE curves). Matplotlib still uses one ``LineCollection``; plotly groups
    the segment widths into at most 16 width levels and emits one
    ``None``-separated trace per level, so the trace count does not grow with
    the number of polylines.
    """

    _param_class = LineParameter

    def __init__(
        self,
        polylines: Sequence[_Polyline],
        params: LineParameter | None = None,
        widths: Sequence[_Coordinates] | None = None,
    ) -> None:
        """Store the polylines, optional per-segment widths, and shared styling.

        Args:
            polylines: One ``(x, y)`` pair per line; each pair must have matching
                lengths. Lines with fewer than two vertices draw nothing.
            params: Optional shared line styling (color, linewidth, alpha).
            widths: Optional per-segment line widths in points, one sequence of
                ``len(x) - 1`` values per polyline. When given, they replace
                ``params.linewidth``; a non-finite width hides its segment.

        Raises:
            ValueError: If any polyline has mismatched ``x`` and ``y`` lengths,
                or ``widths`` does not have one ``len(x) - 1`` sequence per
                polyline.
        """
        super().__init__(params)
        cleaned: list[tuple[np.ndarray, np.ndarray]] = []
        for xs, ys in polylines:
            x_values = as_float_array(xs)
            y_values = as_float_array(ys)
            if x_values.size != y_values.size:
                raise ValueError("each polyline must have matching x and y lengths")
            cleaned.append((x_values, y_values))
        self._polylines = cleaned
        self._widths: list[np.ndarray] | None = None
        if widths is not None:
            if len(widths) != len(cleaned):
                raise ValueError("widths must have one sequence per polyline")
            width_arrays = [as_float_array(values) for values in widths]
            for (x_values, _), values in zip(cleaned, width_arrays, strict=True):
                if values.size != max(x_values.size - 1, 0):
                    raise ValueError("each widths sequence must have len(x) - 1 values")
            self._widths = width_arrays

    def _style(self, effective: DataPlotterParameter) -> tuple[Color, float | None, float]:
        """Return the shared color, line width and opacity of the bundle."""
        color = _DEFAULT_COLOR
        linewidth: float | None = None
        alpha: float | None = None
        if isinstance(effective, LineParameter):
            if effective.color is not None:
                color = effective.color
            linewidth = effective.linewidth
            alpha = effective.alpha
        opacity = alpha if alpha is not None else color.to_rgba()[3]
        return color, linewidth, float(opacity)

    def _paths(self) -> list[np.ndarray]:
        """Return every finite run of every polyline as an ``(n, 2)`` vertex array."""
        paths: list[np.ndarray] = []
        for x_values, y_values in self._polylines:
            for run in finite_runs(x_values, y_values):
                paths.append(np.column_stack((x_values[run], y_values[run])))
        return paths

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the bundle as one ``LineCollection``.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling overriding the stored params.
        """
        effective = self._effective_params(params)
        color, linewidth, opacity = self._style(effective)
        kwargs: dict[str, Any] = {"colors": [color.set_opacity(opacity).to_rgba()]}
        if self._widths is not None:
            segments, _, segment_widths = polyline_segments(self._polylines, self._widths)
            if segments.shape[0] == 0:
                return
            collection = LineCollection(
                as_segment_list(segments), linewidths=segment_widths, **kwargs
            )
        else:
            paths = self._paths()
            if not paths:
                return
            if linewidth is not None:
                kwargs["linewidths"] = [linewidth]
            collection = LineCollection(paths, **kwargs)
        ax = canvas.ax()
        ax.add_collection(collection)
        ax.autoscale_view()

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the bundle as one trace, or one trace per width level with ``widths``.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        color, linewidth, opacity = self._style(effective)
        # The opacity goes into the line color (not the trace opacity) so that
        # overlapping polylines compound like matplotlib's translucent lines.
        plotly_color = effective._color_to_plotly(color.set_opacity(opacity))
        traces: list[Any] = []
        if self._widths is not None:
            segments, continues, segment_widths = polyline_segments(self._polylines, self._widths)
            if segments.shape[0] == 0:
                return
            labels, levels = quantize_levels(segment_widths, MAX_PLOTLY_LEVELS)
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
        else:
            paths = self._paths()
            if not paths:
                return
            separator = np.full((1, 2), np.nan)
            joined = np.concatenate([part for path in paths for part in (path, separator)][:-1])
            line: dict[str, Any] = {"color": plotly_color}
            if linewidth is not None:
                line["width"] = linewidth
            traces.append(
                go.Scatter(
                    x=joined[:, 0],
                    y=joined[:, 1],
                    mode="lines",
                    line=line,
                    connectgaps=False,
                    showlegend=False,
                )
            )
        canvas.fig().add_traces(traces)
