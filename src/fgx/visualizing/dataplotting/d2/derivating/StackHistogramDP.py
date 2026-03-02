"""Derived stacked histogram plotter with one style per stacked layer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.HistogramDP import Histogram_DP2, HistogramParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class StackHistogram_DP2(DataPlotter):
    """Stacked histogram with one color/style configuration per stacked layer.

    Args:
        values: Sequence of 1D value arrays; each array is one stacked layer.
        params: One parameter set applied to all layers or one per layer.
    """

    def __init__(
        self,
        values: Sequence[NDArray[np.floating]],
        params: HistogramParams | dict[str, Any] | Sequence[HistogramParams | dict[str, Any]],
    ):
        """Create a stacked histogram plotter."""
        self.values = [as_1d(v).astype(float, copy=False) for v in values]
        if not self.values:
            raise ValueError("StackHistogram_DP2: at least one value series is required")

        self.params = self._normalize_params(params, count=len(self.values))
        self.horizontal = self._resolve_horizontal(self.params)
        self.bin_count = self._resolve_bin_count(self.params)
        self.density = self._resolve_shared_bool(self.params, "density")
        self.cumulative = self._resolve_shared_bool(self.params, "cumulative")

        self.bin_edges = np.histogram_bin_edges(np.concatenate(self.values), bins=self.bin_count)
        self.counts = self._compute_histograms(
            self.values,
            self.bin_edges,
            density=self.density,
            cumulative=self.cumulative,
        )

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render stacked histogram bars to Matplotlib."""
        bin_left = self.bin_edges[:-1]
        bin_width = np.diff(self.bin_edges)
        stack_base = np.zeros_like(bin_left, dtype=float)

        for counts, params in zip(self.counts, self.params):
            kwargs = self._mpl_bar_kwargs(params, include_label=self._label_active)
            if self.horizontal:
                axis.ax.barh(bin_left, counts, height=bin_width, left=stack_base, align="edge", **kwargs)
            else:
                axis.ax.bar(bin_left, counts, width=bin_width, bottom=stack_base, align="edge", **kwargs)
            stack_base = stack_base + counts

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render stacked histogram bars to Plotly."""
        axis.fig.update_layout(barmode="stack")

        bin_left = self.bin_edges[:-1]
        bin_width = np.diff(self.bin_edges)
        bin_center = bin_left + (bin_width / 2.0)

        for counts, params in zip(self.counts, self.params):
            kwargs: dict[str, Any]
            if self.horizontal:
                kwargs = {
                    "x": counts.tolist(),
                    "y": bin_center.tolist(),
                    "orientation": "h",
                    "width": bin_width.tolist(),
                }
            else:
                kwargs = {
                    "x": bin_center.tolist(),
                    "y": counts.tolist(),
                    "orientation": "v",
                    "width": bin_width.tolist(),
                }

            marker_cfg: dict[str, Any] = {}
            if params.color is not None:
                marker_cfg["color"] = params.color.to_plotly()

            if params.linewidth is not None or params.color is not None:
                line_cfg: dict[str, Any] = {}
                if params.linewidth is not None:
                    line_cfg["width"] = params.linewidth
                if params.color is not None:
                    line_cfg["color"] = params.color.to_plotly()
                marker_cfg["line"] = line_cfg

            if marker_cfg:
                kwargs["marker"] = marker_cfg

            if params.alpha is not None:
                kwargs["opacity"] = params.alpha

            if self._label_active and params.label is not None:
                kwargs["name"] = params.label
            else:
                kwargs["showlegend"] = False

            axis.add_trace(go.Bar(**kwargs))

    @staticmethod
    def _normalize_params(
        params: HistogramParams | dict[str, Any] | Sequence[HistogramParams | dict[str, Any]], count: int
    ) -> list[HistogramParams]:
        """Normalize parameter input to one ``HistogramParams`` per series."""
        if isinstance(params, dict):
            shared = HistogramParams.from_dict(params)
            return [replace(shared) for _ in range(count)]

        if isinstance(params, HistogramParams):
            return [replace(params) for _ in range(count)]

        normalized: list[HistogramParams] = []
        for item in params:
            if isinstance(item, dict):
                normalized.append(HistogramParams.from_dict(item))
            else:
                normalized.append(replace(item))

        if len(normalized) != count:
            raise ValueError(f"StackHistogram_DP2: expected {count} params entries, got {len(normalized)}")
        return normalized

    @staticmethod
    def _resolve_horizontal(params: Sequence[HistogramParams]) -> bool:
        """Resolve shared histogram orientation across stacked layers."""
        orientations = [Histogram_DP2._is_horizontal(p.orientation) for p in params if p.orientation is not None]
        if not orientations:
            return False
        first = orientations[0]
        if any(item != first for item in orientations[1:]):
            raise ValueError("StackHistogram_DP2: all layer orientations must match")
        return first

    @staticmethod
    def _resolve_bin_count(params: Sequence[HistogramParams]) -> int:
        """Resolve shared bin count across stacked layers."""
        bins = [int(p.bins) for p in params if p.bins is not None]
        if not bins:
            return 10
        first = bins[0]
        if any(item != first for item in bins[1:]):
            raise ValueError("StackHistogram_DP2: all layer bins values must match")
        return first

    @staticmethod
    def _resolve_shared_bool(params: Sequence[HistogramParams], field: str) -> bool:
        """Resolve shared bool option across stacked layers."""
        values = [bool(getattr(p, field)) for p in params if getattr(p, field) is not None]
        if not values:
            return False
        first = values[0]
        if any(item != first for item in values[1:]):
            raise ValueError(f"StackHistogram_DP2: all layer '{field}' values must match")
        return first

    @staticmethod
    def _compute_histograms(
        values: Sequence[NDArray[np.floating]],
        bin_edges: NDArray[np.floating],
        density: bool,
        cumulative: bool,
    ) -> list[NDArray[np.floating]]:
        """Compute all stacked-layer histograms with shared bins."""
        counts = [np.histogram(series, bins=bin_edges)[0].astype(float) for series in values]

        if density:
            total = float(sum(np.sum(layer) for layer in counts))
            widths = np.diff(bin_edges)
            if total > 0.0:
                counts = [layer / (total * widths) for layer in counts]

        if cumulative:
            counts = [np.cumsum(layer) for layer in counts]

        return counts

    @staticmethod
    def _mpl_bar_kwargs(params: HistogramParams, include_label: bool = True) -> dict[str, Any]:
        """Translate histogram params to Matplotlib ``bar`` keyword arguments."""
        kwargs: dict[str, Any] = {}
        if params.color is not None:
            kwargs["color"] = params.color.to_matplotlib()
        if params.alpha is not None:
            kwargs["alpha"] = params.alpha
        if params.linewidth is not None:
            kwargs["linewidth"] = params.linewidth
        if params.linestyle is not None:
            kwargs["linestyle"] = params.linestyle.to_matplotlib()
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["label"] = params.label
        return kwargs
