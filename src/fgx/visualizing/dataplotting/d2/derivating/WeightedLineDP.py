"""Derived weighted 2D line variants with per-segment styling."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from matplotlib import rcParams
from matplotlib.collections import LineCollection
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.d2.primitiving.LineSetDP import LineSet_DP2, LineSetParams
from fgx.visualizing.dataplotting.DataPlotter import MatplotlibAxes, PlotlyAxes


class _WeightedLineBase_DP2(LineSet_DP2):
    """Shared weighted-line base class for per-segment styling."""

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        weights: NDArray[np.floating],
        params: LineParams | LineSetParams | dict[str, Any],
        min_weight: float | None = None,
        max_weight: float | None = None,
    ):
        self.x = as_1d(x).astype(float, copy=False)
        self.y = as_1d(y).astype(float, copy=False)
        check_1d_xy(self.x, self.y, type(self).__name__)

        if self.x.size < 2:
            raise ValueError(f"{type(self).__name__}: at least two points are required")

        resolved_params = self._coerce_params(params)
        segment_weights = self._segment_weights(weights, point_count=self.x.size, cls_name=type(self).__name__)
        self.normalized_weights = self._normalize_weights(segment_weights, min_weight=min_weight, max_weight=max_weight)

        segments = self._build_point_segments(self.x, self.y)
        super().__init__(segments=segments, params=resolved_params)

    @staticmethod
    def _coerce_params(params: LineParams | LineSetParams | dict[str, Any]) -> LineSetParams:
        """Normalize accepted line parameter inputs to ``LineSetParams``."""
        if isinstance(params, dict):
            return LineSetParams.from_dict(params)
        if isinstance(params, LineSetParams):
            return params.copy()
        return LineSetParams.from_dict(params.to_dict())

    @staticmethod
    def _build_point_segments(x: NDArray[np.floating], y: NDArray[np.floating]) -> list[NDArray[np.floating]]:
        """Build consecutive ``(2, 2)`` segments from point arrays."""
        points = np.column_stack((x, y))
        return [points[idx : idx + 2] for idx in range(points.shape[0] - 1)]

    @staticmethod
    def _segment_weights(weights: NDArray[np.floating], point_count: int, cls_name: str) -> NDArray[np.floating]:
        """Normalize point/segment weights to one weight per segment."""
        arr = as_1d(weights).astype(float, copy=False)
        if arr.size == point_count - 1:
            return arr
        if arr.size == point_count:
            return 0.5 * (arr[:-1] + arr[1:])

        raise ValueError(
            f"{cls_name}: weights must have shape {(point_count - 1,)} or {(point_count,)}, got {arr.shape}"
        )

    @staticmethod
    def _normalize_weights(
        weights: NDArray[np.floating], min_weight: float | None, max_weight: float | None
    ) -> NDArray[np.floating]:
        """Normalize segment weights into ``[0, 1]`` scale."""
        if min_weight is None:
            min_ref = float(np.min(weights))
        else:
            min_ref = float(min_weight)

        if max_weight is None:
            max_ref = float(np.max(weights))
        else:
            max_ref = float(max_weight)

        if max_ref < min_ref:
            raise ValueError(f"{_WeightedLineBase_DP2.__name__}: max_weight must be >= min_weight")

        if np.isclose(max_ref, min_ref):
            return np.ones_like(weights, dtype=float)

        normalized = (weights - min_ref) / (max_ref - min_ref)
        return np.clip(normalized, 0.0, 1.0)

    def _group_segments_by_value(
        self, values: NDArray[np.floating], decimals: int = 10
    ) -> list[tuple[float, list[NDArray[np.floating]]]]:
        """Group segments by rounded scalar value while preserving first appearance order."""
        grouped: OrderedDict[float, list[NDArray[np.floating]]] = OrderedDict()
        rounded = np.round(values.astype(float, copy=False), decimals=decimals)

        for idx, segment in enumerate(self.segments):
            key = float(rounded[idx])
            grouped.setdefault(key, []).append(segment)

        return list(grouped.items())

    @staticmethod
    def _segment_values(values: NDArray[np.floating], point_count: int, cls_name: str) -> NDArray[np.floating]:
        """Normalize point/segment scalar values to one value per segment."""
        arr = as_1d(values).astype(float, copy=False)
        if arr.size == point_count - 1:
            return arr
        if arr.size == point_count:
            return 0.5 * (arr[:-1] + arr[1:])
        raise ValueError(
            f"{cls_name}: scalar values must have shape {(point_count - 1,)} or {(point_count,)}, got {arr.shape}"
        )

    @staticmethod
    def _normalize_values(values: NDArray[np.floating], min_value: float, max_value: float) -> NDArray[np.floating]:
        """Normalize arbitrary scalar values into ``[0, 1]``."""
        if max_value < min_value:
            raise ValueError(f"{_WeightedLineBase_DP2.__name__}: value_max must be >= value_min")
        if np.isclose(max_value, min_value):
            return np.zeros_like(values, dtype=float)
        normalized = (values - min_value) / (max_value - min_value)
        return np.clip(normalized, 0.0, 1.0)

    @staticmethod
    def _interp_rgba(
        low_rgba: tuple[float, float, float, float],
        high_rgba: tuple[float, float, float, float],
        t: float,
    ) -> tuple[float, float, float, float]:
        """Linearly interpolate between two RGBA colors."""
        return (
            (1.0 - t) * low_rgba[0] + t * high_rgba[0],
            (1.0 - t) * low_rgba[1] + t * high_rgba[1],
            (1.0 - t) * low_rgba[2] + t * high_rgba[2],
            (1.0 - t) * low_rgba[3] + t * high_rgba[3],
        )

    @staticmethod
    def _has_visible_label(label_active: bool, label: str | None) -> bool:
        return label_active and label is not None

    @staticmethod
    def _plotly_rgba(color: str, alpha: float) -> str:
        """Convert a color token plus alpha into Plotly rgba string."""
        red, green, blue, _ = mcolors.to_rgba(color)
        return f"rgba({int(round(red * 255))}, {int(round(green * 255))}, {int(round(blue * 255))}, {alpha:.4f})"


class WeightedWidthLine_DP2(_WeightedLineBase_DP2):
    """Line with segment linewidth controlled by weights.

    ``params.linewidth`` acts as the maximum width. By default, weight ``0`` maps
    to linewidth ``0`` and positive weights are normalized against the observed
    maximum weight.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        weights: NDArray[np.floating],
        params: LineParams | LineSetParams | dict[str, Any],
        min_weight: float | None = 0.0,
        max_weight: float | None = None,
    ):
        """Create a weighted-width line plotter."""
        super().__init__(
            x=x,
            y=y,
            weights=weights,
            params=params,
            min_weight=min_weight,
            max_weight=max_weight,
        )
        max_width = 1.0 if self.params.linewidth is None else float(self.params.linewidth)
        if max_width < 0.0:
            raise ValueError("WeightedWidthLine_DP2: params.linewidth must be non-negative")
        self.segment_widths = self.normalized_weights * max_width

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render weighted widths using Matplotlib ``LineCollection``."""
        kwargs = self.mpl_collection_kwargs(self.params, include_label=self._label_active)
        kwargs.pop("linewidths", None)
        collection = LineCollection(self.segments, linewidths=self.segment_widths, **kwargs)
        axis.ax.add_collection(collection)
        axis.ax.autoscale_view()

        if self.params.marker is not None:
            marker_kwargs = self.mpl_marker_kwargs(self.params)
            axis.ax.plot(self.x, self.y, **marker_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render weighted widths in Plotly by grouping segments with equal widths."""
        grouped_segments = self._group_segments_by_value(self.segment_widths)
        base_kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=False)
        base_kwargs["mode"] = "lines"
        base_line = dict(base_kwargs.get("line", {}))

        show_label = self._has_visible_label(self._label_active, self.params.label)
        for idx, (width, segments) in enumerate(grouped_segments):
            kwargs = dict(base_kwargs)
            line_cfg = dict(base_line)
            line_cfg["width"] = width
            kwargs["line"] = line_cfg

            if show_label and idx == 0:
                kwargs["name"] = self.params.label
            else:
                kwargs["showlegend"] = False

            x_values, y_values = self._flatten_segments(segments)
            axis.add_trace(go.Scatter(x=x_values, y=y_values, **kwargs))

        if self.params.marker is not None:
            marker_kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=False)
            marker_kwargs["mode"] = "markers"
            marker_kwargs.pop("line", None)
            marker_kwargs["showlegend"] = False
            axis.add_trace(go.Scatter(x=self.x, y=self.y, **marker_kwargs))


class WeightedOpacityLine_DP2(_WeightedLineBase_DP2):
    """Line with segment opacity controlled by weights.

    ``params.alpha`` acts as the maximum opacity.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        weights: NDArray[np.floating],
        params: LineParams | LineSetParams | dict[str, Any],
        min_weight: float | None = None,
        max_weight: float | None = None,
    ):
        """Create a weighted-opacity line plotter."""
        super().__init__(
            x=x,
            y=y,
            weights=weights,
            params=params,
            min_weight=min_weight,
            max_weight=max_weight,
        )

        max_opacity = 1.0 if self.params.alpha is None else float(self.params.alpha)
        self.segment_opacities = np.clip(self.normalized_weights * max_opacity, 0.0, 1.0)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render weighted opacities using Matplotlib ``LineCollection``."""
        kwargs = self.mpl_collection_kwargs(self.params, include_label=self._label_active)
        kwargs.pop("alpha", None)
        kwargs.pop("colors", None)

        if self.params.color is not None:
            base_color = self.params.color.to_matplotlib()
        else:
            base_color = rcParams["axes.prop_cycle"].by_key()["color"][0]
        colors = [mcolors.to_rgba(base_color, alpha=float(alpha)) for alpha in self.segment_opacities]

        collection = LineCollection(self.segments, colors=colors, **kwargs)
        axis.ax.add_collection(collection)
        axis.ax.autoscale_view()

        if self.params.marker is not None:
            marker_kwargs = self.mpl_marker_kwargs(self.params)
            axis.ax.plot(self.x, self.y, **marker_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render weighted opacities in Plotly by grouping segments with equal opacity."""
        grouped_segments = self._group_segments_by_value(self.segment_opacities)
        base_kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=False)
        base_kwargs["mode"] = "lines"
        base_kwargs.pop("opacity", None)
        base_line = dict(base_kwargs.get("line", {}))

        base_color = self.params.color.to_plotly() if self.params.color is not None else "blue"

        show_label = self._has_visible_label(self._label_active, self.params.label)
        for idx, (opacity, segments) in enumerate(grouped_segments):
            kwargs = dict(base_kwargs)
            line_cfg = dict(base_line)
            line_cfg["color"] = self._plotly_rgba(base_color, opacity)
            kwargs["line"] = line_cfg

            if show_label and idx == 0:
                kwargs["name"] = self.params.label
            else:
                kwargs["showlegend"] = False

            x_values, y_values = self._flatten_segments(segments)
            axis.add_trace(go.Scatter(x=x_values, y=y_values, **kwargs))

        if self.params.marker is not None:
            marker_kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=False)
            marker_kwargs["mode"] = "markers"
            marker_kwargs.pop("line", None)
            marker_kwargs.pop("opacity", None)

            marker_cfg = dict(marker_kwargs.get("marker", {}))
            marker_cfg["color"] = self._plotly_rgba(base_color, float(np.max(self.segment_opacities)))
            marker_kwargs["marker"] = marker_cfg
            marker_kwargs["showlegend"] = False
            axis.add_trace(go.Scatter(x=self.x, y=self.y, **marker_kwargs))


class WeightedColorOpacityLine_DP2(_WeightedLineBase_DP2):
    """Line with per-segment color from scalar values and opacity from weights."""

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        weights: NDArray[np.floating],
        params: LineParams | LineSetParams | dict[str, Any],
        *,
        color_values: NDArray[np.floating] | None = None,
        low_color: str = "blue",
        high_color: str = "red",
        value_min: float = 0.0,
        value_max: float = 1.0,
        min_weight: float | None = None,
        max_weight: float | None = None,
    ):
        """Create a weighted-opacity line with value-based colors."""
        super().__init__(
            x=x,
            y=y,
            weights=weights,
            params=params,
            min_weight=min_weight,
            max_weight=max_weight,
        )
        max_opacity = 1.0 if self.params.alpha is None else float(self.params.alpha)
        self.segment_opacities = np.clip(self.normalized_weights * max_opacity, 0.0, 1.0)

        segment_values = self._segment_values(
            self.y if color_values is None else np.asarray(color_values, dtype=float),
            point_count=self.x.size,
            cls_name=type(self).__name__,
        )
        normalized_values = self._normalize_values(segment_values, min_value=value_min, max_value=value_max)

        low_rgba = mcolors.to_rgba(low_color, alpha=1.0)
        high_rgba = mcolors.to_rgba(high_color, alpha=1.0)
        self.segment_rgba = [
            self._interp_rgba(low_rgba=low_rgba, high_rgba=high_rgba, t=float(t)) for t in normalized_values
        ]

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render weighted opacities with value-mapped segment colors."""
        kwargs = self.mpl_collection_kwargs(self.params, include_label=self._label_active)
        kwargs.pop("alpha", None)
        kwargs.pop("colors", None)

        colors = [
            (rgba[0], rgba[1], rgba[2], float(alpha)) for rgba, alpha in zip(self.segment_rgba, self.segment_opacities)
        ]
        collection = LineCollection(self.segments, colors=colors, **kwargs)
        axis.ax.add_collection(collection)
        axis.ax.autoscale_view()

        if self.params.marker is not None:
            marker_kwargs = self.mpl_marker_kwargs(self.params)
            axis.ax.plot(self.x, self.y, **marker_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render weighted opacities with value-mapped segment colors in Plotly."""
        base_kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=False)
        base_kwargs["mode"] = "lines"
        base_kwargs.pop("opacity", None)
        base_line = dict(base_kwargs.get("line", {}))

        style_groups: OrderedDict[tuple[int, int, int, int], list[NDArray[np.floating]]] = OrderedDict()
        for segment, rgba, opacity in zip(self.segments, self.segment_rgba, self.segment_opacities):
            key = (
                int(round(rgba[0] * 255.0)),
                int(round(rgba[1] * 255.0)),
                int(round(rgba[2] * 255.0)),
                int(round(float(opacity) * 100.0)),
            )
            style_groups.setdefault(key, []).append(segment)

        show_label = self._has_visible_label(self._label_active, self.params.label)
        for idx, (key, segments) in enumerate(style_groups.items()):
            kwargs = dict(base_kwargs)
            line_cfg = dict(base_line)
            red, green, blue, alpha_int = key
            alpha = float(alpha_int) / 100.0
            line_cfg["color"] = f"rgba({red}, {green}, {blue}, {alpha:.4f})"
            kwargs["line"] = line_cfg

            if show_label and idx == 0:
                kwargs["name"] = self.params.label
            else:
                kwargs["showlegend"] = False

            x_values, y_values = self._flatten_segments(segments)
            axis.add_trace(go.Scatter(x=x_values, y=y_values, **kwargs))


class WeightedColorWidthLine_DP2(_WeightedLineBase_DP2):
    """Line with per-segment color from scalar values and linewidth from weights."""

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        weights: NDArray[np.floating],
        params: LineParams | LineSetParams | dict[str, Any],
        *,
        color_values: NDArray[np.floating] | None = None,
        low_color: str = "blue",
        high_color: str = "red",
        value_min: float = 0.0,
        value_max: float = 1.0,
        min_weight: float | None = 0.0,
        max_weight: float | None = None,
    ):
        """Create a weighted-width line with value-based colors."""
        super().__init__(
            x=x,
            y=y,
            weights=weights,
            params=params,
            min_weight=min_weight,
            max_weight=max_weight,
        )
        max_width = 1.0 if self.params.linewidth is None else float(self.params.linewidth)
        if max_width < 0.0:
            raise ValueError("WeightedColorWidthLine_DP2: params.linewidth must be non-negative")
        self.segment_widths = self.normalized_weights * max_width
        self.base_alpha = 1.0 if self.params.alpha is None else float(self.params.alpha)

        segment_values = self._segment_values(
            self.y if color_values is None else np.asarray(color_values, dtype=float),
            point_count=self.x.size,
            cls_name=type(self).__name__,
        )
        normalized_values = self._normalize_values(segment_values, min_value=value_min, max_value=value_max)

        low_rgba = mcolors.to_rgba(low_color, alpha=1.0)
        high_rgba = mcolors.to_rgba(high_color, alpha=1.0)
        self.segment_rgba = [
            self._interp_rgba(low_rgba=low_rgba, high_rgba=high_rgba, t=float(t)) for t in normalized_values
        ]

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render weighted widths with value-mapped segment colors."""
        kwargs = self.mpl_collection_kwargs(self.params, include_label=self._label_active)
        kwargs.pop("alpha", None)
        kwargs.pop("colors", None)
        kwargs.pop("linewidths", None)

        colors = [(rgba[0], rgba[1], rgba[2], self.base_alpha) for rgba in self.segment_rgba]
        collection = LineCollection(self.segments, colors=colors, linewidths=self.segment_widths, **kwargs)
        axis.ax.add_collection(collection)
        axis.ax.autoscale_view()

        if self.params.marker is not None:
            marker_kwargs = self.mpl_marker_kwargs(self.params)
            axis.ax.plot(self.x, self.y, **marker_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render weighted widths with value-mapped segment colors in Plotly."""
        base_kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=False)
        base_kwargs["mode"] = "lines"
        base_kwargs.pop("opacity", None)
        base_line = dict(base_kwargs.get("line", {}))

        style_groups: OrderedDict[tuple[int, int, int, int, int], list[NDArray[np.floating]]] = OrderedDict()
        for segment, rgba, width in zip(self.segments, self.segment_rgba, self.segment_widths):
            key = (
                int(round(rgba[0] * 255.0)),
                int(round(rgba[1] * 255.0)),
                int(round(rgba[2] * 255.0)),
                int(round(self.base_alpha * 100.0)),
                int(round(float(width) * 100.0)),
            )
            style_groups.setdefault(key, []).append(segment)

        show_label = self._has_visible_label(self._label_active, self.params.label)
        for idx, (key, segments) in enumerate(style_groups.items()):
            kwargs = dict(base_kwargs)
            line_cfg = dict(base_line)
            red, green, blue, alpha_int, width_int = key
            alpha = float(alpha_int) / 100.0
            width = float(width_int) / 100.0
            line_cfg["color"] = f"rgba({red}, {green}, {blue}, {alpha:.4f})"
            line_cfg["width"] = width
            kwargs["line"] = line_cfg

            if show_label and idx == 0:
                kwargs["name"] = self.params.label
            else:
                kwargs["showlegend"] = False

            x_values, y_values = self._flatten_segments(segments)
            axis.add_trace(go.Scatter(x=x_values, y=y_values, **kwargs))
