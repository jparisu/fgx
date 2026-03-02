"""Derived accumulated 2D area plotter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import Area_DP2, AreaParams
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class AccumulatedArea_DP2(DataPlotter):
    """Stack and render multiple area series accumulated on top of each other.

    Args:
        x: Shared 1D x-values.
        ys: Sequence of 1D y-series to accumulate.
        params: One area parameter set applied to all series or one per series.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        ys: Sequence[NDArray[np.floating]],
        params: AreaParams | dict[str, Any] | Sequence[AreaParams | dict[str, Any]],
    ):
        """Create an accumulated-area plotter."""
        self.x = as_1d(x).astype(float, copy=False)
        self.ys = [as_1d(series).astype(float, copy=False) for series in ys]

        if not self.ys:
            raise ValueError("AccumulatedArea_DP2: at least one y-series is required")

        for idx, series in enumerate(self.ys):
            check_1d_xy(self.x, series, f"AccumulatedArea_DP2[{idx}]")

        self.params = self._normalize_params(params, count=len(self.ys))

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render accumulated areas to Matplotlib."""
        for bottom, top, params in self._iter_stacked_series():
            axis.ax.fill_between(
                self.x,
                bottom,
                top,
                **Area_DP2.mpl_fill_kwargs(params, include_label=self._label_active),
            )
            line_kwargs = Line_DP2.mpl_line_kwargs(params, include_label=False)
            if line_kwargs:
                axis.ax.plot(self.x, top, **line_kwargs)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render accumulated areas to Plotly using ``tozeroy``/``tonexty`` fill."""
        for idx, (_, top, params) in enumerate(self._iter_stacked_series()):
            fill_mode = "tozeroy" if idx == 0 else "tonexty"
            axis.add_trace(
                go.Scatter(
                    x=self.x,
                    y=top,
                    fill=fill_mode,
                    **Area_DP2.plotly_area_kwargs(params, include_label=self._label_active),
                )
            )

    def _iter_stacked_series(self) -> list[tuple[NDArray[np.floating], NDArray[np.floating], AreaParams]]:
        """Return ``(bottom, top, params)`` tuples for each accumulated area layer."""
        stacked: list[tuple[NDArray[np.floating], NDArray[np.floating], AreaParams]] = []
        current = np.zeros_like(self.x, dtype=float)
        for series, params in zip(self.ys, self.params):
            top = current + series
            stacked.append((current.copy(), top.copy(), params))
            current = top
        return stacked

    @staticmethod
    def _normalize_params(
        params: AreaParams | dict[str, Any] | Sequence[AreaParams | dict[str, Any]], count: int
    ) -> list[AreaParams]:
        """Normalize parameter input to one ``AreaParams`` per area layer."""
        if isinstance(params, dict):
            shared = AreaParams.from_dict(params)
            return [replace(shared) for _ in range(count)]

        if isinstance(params, AreaParams):
            return [replace(params) for _ in range(count)]

        normalized: list[AreaParams] = []
        for item in params:
            if isinstance(item, dict):
                normalized.append(AreaParams.from_dict(item))
            else:
                normalized.append(replace(item))

        if len(normalized) != count:
            raise ValueError(f"AccumulatedArea_DP2: expected {count} params entries, got {len(normalized)}")
        return normalized
