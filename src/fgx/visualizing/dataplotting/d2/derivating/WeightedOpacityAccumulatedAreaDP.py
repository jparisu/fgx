"""Derived stacked-area plotter with opacity controlled by feature weights."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from matplotlib.collections import LineCollection, PolyCollection
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import AreaParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class WeightedOpacityAccumulatedArea_DP2(DataPlotter):
    """Render stacked areas while modulating opacity with a weight profile.

    The stacked heights are taken directly from ``ys``. ``weights`` only changes the
    opacity along the x-axis, so callers can keep probabilities normalized to one
    while still showing decreasing support.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        ys: Sequence[NDArray[np.floating]],
        weights: NDArray[np.floating],
        params: AreaParams | dict[str, Any] | Sequence[AreaParams | dict[str, Any]],
        min_weight: float | None = 0.0,
        max_weight: float | None = None,
    ):
        """Create a weighted-opacity accumulated-area plotter."""
        self.x = as_1d(x).astype(float, copy=False)
        self.ys = [as_1d(series).astype(float, copy=False) for series in ys]

        if not self.ys:
            raise ValueError("WeightedOpacityAccumulatedArea_DP2: at least one y-series is required")

        for idx, series in enumerate(self.ys):
            check_1d_xy(self.x, series, f"WeightedOpacityAccumulatedArea_DP2[{idx}]")

        self.params = self._normalize_params(params, count=len(self.ys))
        self.point_weights = self._resolve_point_weights(weights, point_count=self.x.size)
        self.point_opacities = self._normalize_weights(
            self.point_weights,
            min_weight=min_weight,
            max_weight=max_weight,
        )
        self.segment_opacities = 0.5 * (self.point_opacities[:-1] + self.point_opacities[1:])

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render weighted-opacity stacked areas to Matplotlib."""
        for bottom, top, params in self._iter_stacked_series():
            polygons, facecolors = self._matplotlib_polygons(bottom=bottom, top=top, params=params)
            if polygons:
                collection = PolyCollection(
                    polygons,
                    facecolors=facecolors,
                    edgecolors="none",
                    label=params.label if self._label_active and params.label is not None else None,
                    zorder=params.zorder,
                )
                axis.ax.add_collection(collection)

            line_segments, line_colors = self._matplotlib_line_segments(top=top, params=params)
            if line_segments:
                line_kwargs: dict[str, Any] = {
                    "colors": line_colors,
                    "linewidths": 1.0 if params.linewidth is None else params.linewidth,
                }
                if params.linestyle is not None:
                    line_kwargs["linestyles"] = params.linestyle.to_matplotlib()
                if params.zorder is not None:
                    line_kwargs["zorder"] = params.zorder
                axis.ax.add_collection(LineCollection(line_segments, **line_kwargs))

        axis.ax.autoscale_view()

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render weighted-opacity stacked areas to Plotly."""
        for bottom, top, params in self._iter_stacked_series():
            fill_color = self._resolved_fill_color(params)
            max_fill_alpha = self._max_fill_alpha(params)

            first_segment = True
            for idx, opacity in enumerate(self.segment_opacities):
                alpha = float(np.clip(opacity * max_fill_alpha, 0.0, 1.0))
                if alpha <= 0.0:
                    continue

                segment_x = np.asarray(
                    [self.x[idx], self.x[idx + 1], self.x[idx + 1], self.x[idx]],
                    dtype=float,
                )
                segment_y = np.asarray(
                    [bottom[idx], bottom[idx + 1], top[idx + 1], top[idx]],
                    dtype=float,
                )

                trace_kwargs: dict[str, Any] = {
                    "x": segment_x,
                    "y": segment_y,
                    "mode": "lines",
                    "fill": "toself",
                    "fillcolor": self._plotly_rgba(fill_color, alpha),
                    "line": {"width": 0, "color": self._plotly_rgba(fill_color, 0.0)},
                    "hoverinfo": "skip",
                }
                if self._label_active and first_segment and params.label is not None:
                    trace_kwargs["name"] = params.label
                else:
                    trace_kwargs["showlegend"] = False

                axis.add_trace(go.Scatter(**trace_kwargs))
                first_segment = False

            line_color = self._resolved_line_color(params)
            max_line_alpha = self._max_line_alpha(params)
            for idx, opacity in enumerate(self.segment_opacities):
                alpha = float(np.clip(opacity * max_line_alpha, 0.0, 1.0))
                if alpha <= 0.0:
                    continue

                line_cfg: dict[str, Any] = {
                    "color": self._plotly_rgba(line_color, alpha),
                    "width": 1.0 if params.linewidth is None else params.linewidth,
                }
                if params.linestyle is not None:
                    line_cfg["dash"] = params.linestyle.to_plotly()

                axis.add_trace(
                    go.Scatter(
                        x=np.asarray([self.x[idx], self.x[idx + 1]], dtype=float),
                        y=np.asarray([top[idx], top[idx + 1]], dtype=float),
                        mode="lines",
                        line=line_cfg,
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

    def _iter_stacked_series(self) -> list[tuple[NDArray[np.floating], NDArray[np.floating], AreaParams]]:
        """Return ``(bottom, top, params)`` tuples for each stacked area layer."""
        stacked: list[tuple[NDArray[np.floating], NDArray[np.floating], AreaParams]] = []
        current = np.zeros_like(self.x, dtype=float)
        for series, params in zip(self.ys, self.params):
            top = current + series
            stacked.append((current.copy(), top.copy(), params))
            current = top
        return stacked

    def _matplotlib_polygons(
        self,
        *,
        bottom: NDArray[np.floating],
        top: NDArray[np.floating],
        params: AreaParams,
    ) -> tuple[list[NDArray[np.floating]], list[tuple[float, float, float, float]]]:
        """Build one filled quadrilateral per x-segment for Matplotlib."""
        fill_color = self._resolved_fill_color(params)
        max_fill_alpha = self._max_fill_alpha(params)

        polygons: list[NDArray[np.floating]] = []
        facecolors: list[tuple[float, float, float, float]] = []
        for idx, opacity in enumerate(self.segment_opacities):
            alpha = float(np.clip(opacity * max_fill_alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue

            polygons.append(
                np.asarray(
                    [
                        [self.x[idx], bottom[idx]],
                        [self.x[idx + 1], bottom[idx + 1]],
                        [self.x[idx + 1], top[idx + 1]],
                        [self.x[idx], top[idx]],
                    ],
                    dtype=float,
                )
            )
            facecolors.append(mcolors.to_rgba(fill_color, alpha=alpha))
        return polygons, facecolors

    def _matplotlib_line_segments(
        self,
        *,
        top: NDArray[np.floating],
        params: AreaParams,
    ) -> tuple[list[NDArray[np.floating]], list[tuple[float, float, float, float]]]:
        """Build one colored top-boundary segment per x-interval for Matplotlib."""
        line_color = self._resolved_line_color(params)
        max_line_alpha = self._max_line_alpha(params)

        line_segments: list[NDArray[np.floating]] = []
        line_colors: list[tuple[float, float, float, float]] = []
        for idx, opacity in enumerate(self.segment_opacities):
            alpha = float(np.clip(opacity * max_line_alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue

            line_segments.append(
                np.asarray(
                    [
                        [self.x[idx], top[idx]],
                        [self.x[idx + 1], top[idx + 1]],
                    ],
                    dtype=float,
                )
            )
            line_colors.append(mcolors.to_rgba(line_color, alpha=alpha))
        return line_segments, line_colors

    @staticmethod
    def _normalize_params(
        params: AreaParams | dict[str, Any] | Sequence[AreaParams | dict[str, Any]],
        count: int,
    ) -> list[AreaParams]:
        """Normalize parameter input to one ``AreaParams`` per stacked layer."""
        if isinstance(params, dict):
            shared = AreaParams.from_dict(params)
            return [shared.copy() for _ in range(count)]

        if isinstance(params, AreaParams):
            return [params.copy() for _ in range(count)]

        normalized: list[AreaParams] = []
        for item in params:
            if isinstance(item, dict):
                normalized.append(AreaParams.from_dict(item))
            else:
                normalized.append(item.copy())

        if len(normalized) != count:
            raise ValueError(
                f"WeightedOpacityAccumulatedArea_DP2: expected {count} params entries, got {len(normalized)}"
            )
        return normalized

    @staticmethod
    def _resolve_point_weights(weights: NDArray[np.floating], point_count: int) -> NDArray[np.floating]:
        """Normalize accepted weight layouts to one weight per x-point."""
        arr = as_1d(weights).astype(float, copy=False)
        if arr.size == point_count:
            return arr
        if arr.size == point_count - 1:
            if point_count == 2:
                return np.asarray([arr[0], arr[0]], dtype=float)

            point_weights = np.empty(point_count, dtype=float)
            point_weights[0] = arr[0]
            point_weights[-1] = arr[-1]
            point_weights[1:-1] = 0.5 * (arr[:-1] + arr[1:])
            return point_weights

        raise ValueError(
            "WeightedOpacityAccumulatedArea_DP2: weights must have shape "
            f"{(point_count,)} or {(point_count - 1,)}, got {arr.shape}"
        )

    @staticmethod
    def _normalize_weights(
        weights: NDArray[np.floating],
        *,
        min_weight: float | None,
        max_weight: float | None,
    ) -> NDArray[np.floating]:
        """Normalize weights into ``[0, 1]`` without hiding true low support."""
        min_ref = 0.0 if min_weight is None else float(min_weight)
        max_ref = float(np.max(weights)) if max_weight is None else float(max_weight)

        if max_ref < min_ref:
            raise ValueError("WeightedOpacityAccumulatedArea_DP2: max_weight must be >= min_weight")

        if np.isclose(max_ref, min_ref):
            if np.isclose(max_ref, 0.0):
                return np.zeros_like(weights, dtype=float)
            return np.ones_like(weights, dtype=float)

        normalized = (weights - min_ref) / (max_ref - min_ref)
        return np.clip(normalized, 0.0, 1.0)

    @staticmethod
    def _resolved_fill_color(params: AreaParams) -> str:
        """Return the fill color token for a layer."""
        color = params.fillcolor if params.fillcolor is not None else params.color
        if color is None:
            return "blue"
        return color.to_matplotlib()

    @staticmethod
    def _resolved_line_color(params: AreaParams) -> str:
        """Return the line color token for a layer outline."""
        color = params.color if params.color is not None else params.fillcolor
        if color is None:
            return "blue"
        return color.to_matplotlib()

    @staticmethod
    def _max_fill_alpha(params: AreaParams) -> float:
        """Return the maximum fill alpha contributed by style params."""
        alpha = params.fill_alpha if params.fill_alpha is not None else params.alpha
        if alpha is None:
            return 1.0
        return float(np.clip(alpha, 0.0, 1.0))

    @staticmethod
    def _max_line_alpha(params: AreaParams) -> float:
        """Return the maximum outline alpha contributed by style params."""
        alpha = params.alpha if params.alpha is not None else params.fill_alpha
        if alpha is None:
            return 1.0
        return float(np.clip(alpha, 0.0, 1.0))

    @staticmethod
    def _plotly_rgba(color: str, alpha: float) -> str:
        """Convert a color token plus alpha into a Plotly rgba string."""
        red, green, blue, _ = mcolors.to_rgba(color)
        return f"rgba({int(round(red * 255))}, {int(round(green * 255))}, {int(round(blue * 255))}, {alpha:.4f})"
