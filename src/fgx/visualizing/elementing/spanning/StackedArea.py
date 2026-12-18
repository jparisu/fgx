"""Stacked filled-area element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing._shared import as_float_array, require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.spanning._shared import band_polygons
from fgx.visualizing.elementing.spanning.StackedAreaParameter import StackedAreaParameter


class StackedArea(DataPlotter):
    """Render multiple filled bands stacked vertically over a shared x axis.

    Band ``k`` spans from the sum of the series below it to that sum plus its
    own series. A non-finite value leaves a gap at that position in its band
    and in every band stacked above it, identically on both backends (plotly
    draws each band as one ``fill="toself"`` trace, not a plotly stack group,
    so missing values are never read as zero).
    """

    _param_class = StackedAreaParameter

    def __init__(
        self,
        x: Sequence[float],
        ys: Sequence[Sequence[float]],
        params: StackedAreaParameter | None = None,
        labels: Sequence[str] | None = None,
    ) -> None:
        """Store the shared x axis, the series to stack and their optional labels.

        Args:
            x: Shared x coordinates.
            ys: One inner sequence per band; bands stack cumulatively.
            params: Optional default styling.
            labels: Optional legend label per band. On plotly each labelled
                band becomes a legend entry (its legend group is the label); on
                matplotlib the label is attached to the band, so ``Axes.legend``
                lists it.

        Raises:
            ValueError: If any series length differs from ``len(x)``, or if
                ``labels`` does not have one entry per series.
        """
        super().__init__(params)
        for series in ys:
            if len(series) != len(x):
                raise ValueError("every series in ys must match the length of x")
        if labels is not None and len(labels) != len(ys):
            raise ValueError("labels must have one entry per series in ys")
        self.x = x
        self.ys = ys
        self.labels = list(labels) if labels is not None else None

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
        """Draw one ``fill_between`` band per series.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If the effective ``colors`` do not match the series count.
        """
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
            if self.labels is not None:
                kwargs["label"] = self.labels[index]
            ax.fill_between(self.x, lower, upper, **kwargs)
            lower = upper

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw one ``fill="toself"`` trace per series.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling overriding the stored params.

        Raises:
            ValueError: If the effective ``colors`` do not match the series count.
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        colors = self._resolved_colors(effective)
        alpha = effective.alpha if isinstance(effective, StackedAreaParameter) else None
        x = as_float_array(self.x)
        lower = np.zeros(x.size)
        traces: list[Any] = []
        for index, series in enumerate(self.ys):
            upper = lower + as_float_array(series)
            xs, ys = band_polygons(x, lower, upper)
            lower = upper
            trace_kwargs: dict[str, Any] = {
                "fill": "toself",
                "mode": "lines",
                "line": {"width": 0},
                "connectgaps": False,
                "showlegend": False,
            }
            if colors is not None:
                color = colors[index]
                if alpha is not None:
                    color = color.set_opacity(alpha)
                trace_kwargs["fillcolor"] = effective._color_to_plotly(color)
            if self.labels is not None:
                label = self.labels[index]
                trace_kwargs.update(name=label, legendgroup=label, showlegend=True)
            traces.append(go.Scatter(x=xs, y=ys, **trace_kwargs))
        canvas.fig().add_traces(traces)
