"""2D line-set plotter using collection rendering for efficiency."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from matplotlib.collections import LineCollection
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


@dataclass
class LineSetParams(LineParams):
    """Configuration values for line-set rendering.

    This class inherits the full parameter surface of ``LineParams``.
    """


class LineSet_DP2(DataPlotter):
    """Efficient renderer for multiple 2D polylines.

    Args:
        segments: Sequence of polyline segments.
            Each segment may be:
            - ``(N, 2)`` array ``[[x0, y0], [x1, y1], ...]``
            - tuple/list ``(x_values, y_values)`` of matching 1D arrays.
        params: ``LineSetParams`` instance or dict that can be converted to one.
    """

    def __init__(self, segments: NDArray[np.floating] | Sequence[Any], params: LineSetParams | dict[str, Any]):
        """Create a line-set plotter from segments and style parameters."""
        self.segments = self._normalize_segments(segments)
        if isinstance(params, dict):
            self.params = LineSetParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this line-set to Matplotlib using ``LineCollection``."""
        collection = LineCollection(
            self.segments,
            **self.mpl_collection_kwargs(self.params, include_label=self._label_active),
        )
        axis.ax.add_collection(collection)
        axis.ax.autoscale_view()

        if self.params.marker is not None:
            marker_kwargs = self.mpl_marker_kwargs(self.params)
            for segment in self.segments:
                axis.ax.plot(segment[:, 0], segment[:, 1], **marker_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this line-set to Plotly as a single disconnected trace."""
        x_values, y_values = self._flatten_segments(self.segments)
        kwargs = Line_DP2.plotly_line_kwargs(self.params, include_label=self._label_active)
        axis.add_trace(go.Scatter(x=x_values, y=y_values, **kwargs))

    @classmethod
    def mpl_collection_kwargs(cls, params: LineSetParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``LineSetParams`` to Matplotlib ``LineCollection`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include ``label`` key when available.
        """
        kwargs: dict[str, Any] = {}
        if params.color is not None:
            kwargs["colors"] = params.color.to_matplotlib()
        if params.alpha is not None:
            kwargs["alpha"] = params.alpha
        if params.linewidth is not None:
            kwargs["linewidths"] = params.linewidth
        if params.linestyle is not None:
            kwargs["linestyles"] = params.linestyle.to_matplotlib()
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["label"] = params.label
        return kwargs

    @classmethod
    def mpl_marker_kwargs(cls, params: LineSetParams) -> dict[str, Any]:
        """Translate marker-related ``LineSetParams`` to Matplotlib ``plot`` kwargs."""
        marker = params.marker
        if marker is None:
            raise ValueError("LineSet_DP2: marker kwargs requested but params.marker is None")

        kwargs: dict[str, Any] = {"linestyle": "None", "marker": marker.to_matplotlib()}
        if params.color is not None:
            kwargs["color"] = params.color.to_matplotlib()
        if params.alpha is not None:
            kwargs["alpha"] = params.alpha
        if params.markersize is not None:
            kwargs["markersize"] = params.markersize
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        return kwargs

    @staticmethod
    def _normalize_segments(segments: NDArray[np.floating] | Sequence[Any]) -> list[NDArray[np.floating]]:
        """Normalize supported segment input layouts to a list of ``(N, 2)`` arrays."""
        if isinstance(segments, np.ndarray):
            if segments.ndim == 3 and segments.shape[-1] == 2:
                normalized = [np.asarray(seg, dtype=float) for seg in segments]
            elif segments.ndim == 2 and segments.shape[1] == 2:
                normalized = [np.asarray(segments, dtype=float)]
            else:
                raise ValueError(
                    f"LineSet_DP2: ndarray segments must have shape (M, N, 2) or (N, 2); got {segments.shape}"
                )
            return LineSet_DP2._validate_segments(normalized)

        # Support a single segment passed as (x_values, y_values).
        if isinstance(segments, (tuple, list)) and len(segments) == 2:
            first = np.asarray(segments[0])
            second = np.asarray(segments[1])
            if first.ndim == 1 and second.ndim == 1:
                x = as_1d(segments[0])
                y = as_1d(segments[1])
                if x.shape != y.shape:
                    raise ValueError(f"LineSet_DP2: segment x/y must share shape; got {x.shape} vs {y.shape}")
                return LineSet_DP2._validate_segments([np.column_stack((x, y))])

        normalized_segments: list[NDArray[np.floating]] = []
        for item in segments:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                x = as_1d(item[0])
                y = as_1d(item[1])
                if x.shape != y.shape:
                    raise ValueError(f"LineSet_DP2: segment x/y must share shape; got {x.shape} vs {y.shape}")
                normalized_segments.append(np.column_stack((x, y)))
                continue

            arr = np.asarray(item, dtype=float)
            if arr.ndim != 2:
                raise ValueError(f"LineSet_DP2: segment must be 2D; got ndim={arr.ndim}")
            if arr.shape[1] == 2:
                normalized_segments.append(arr)
                continue
            if arr.shape[0] == 2:
                normalized_segments.append(np.column_stack((arr[0], arr[1])))
                continue
            raise ValueError(f"LineSet_DP2: segment must have shape (N, 2) or (2, N); got {arr.shape}")

        return LineSet_DP2._validate_segments(normalized_segments)

    @staticmethod
    def _validate_segments(segments: Iterable[NDArray[np.floating]]) -> list[NDArray[np.floating]]:
        """Validate that each segment has at least two points."""
        validated: list[NDArray[np.floating]] = []
        for segment in segments:
            arr = np.asarray(segment, dtype=float)
            if arr.shape[0] < 2:
                raise ValueError(f"LineSet_DP2: each segment must contain at least two points; got {arr.shape[0]}")
            validated.append(arr)

        if not validated:
            raise ValueError("LineSet_DP2: at least one segment is required")
        return validated

    @staticmethod
    def _flatten_segments(segments: Sequence[NDArray[np.floating]]) -> tuple[list[float | None], list[float | None]]:
        """Flatten segments with ``None`` separators for disconnected Plotly traces."""
        x_values: list[float | None] = []
        y_values: list[float | None] = []
        for segment in segments:
            x_values.extend(segment[:, 0].tolist())
            y_values.extend(segment[:, 1].tolist())
            x_values.append(None)
            y_values.append(None)
        return x_values, y_values
